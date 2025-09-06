use std::sync::Arc;
use std::{cell::Cell, hash::Hash, marker::PhantomData, ops::AddAssign};

use crossbeam::channel::Sender;

/// An enum that simply stores all possible cleanup messages.
///
/// These are used to clean unused GPU resources
#[derive(Debug)]
pub(super) enum CleanupObjectMessage {
    Texture(mq::TextureId),
    Pipeline(mq::Pipeline),
    Shader(mq::ShaderId),
    Buffer(mq::BufferId),
}

/// I will explain this monstrosity...
///
/// Essentially, this is a macro that simply defines custom RAII GPU objects. Why? Because we're trading slight
/// performance overhead for absolute stability, which is crucial.
///
/// The input goes as follows:
/// `NewStructName <- UnsafeMiniquadType as (CleanupObjectMessage variant)`
macro_rules! def_rc_gpu_object {
    ($($name:ident <- $original:path as $variant:ident), *) => {
        $(
            #[derive(Clone)]
            pub struct $name(Arc<$original>, Sender<CleanupObjectMessage>);

            impl $name {
                #[allow(dead_code)]
                fn new(value: $original, cleanup_sender: Sender<CleanupObjectMessage>) -> Self {
                    Self(Arc::new(value), cleanup_sender)
                }
            }

            impl Drop for $name {
                fn drop(&mut self) {
                    if Arc::strong_count(&self.0) < 2 {
                        // This operation can fail when say, we're closing our application, thus the channel
                        // will get dropped as well. That's why we're not unwrapping here
                        let _ = self.1.send( CleanupObjectMessage::$variant(*self.0) );
                    }
                }
            }
        )*
    };
}

def_rc_gpu_object!(
    MqPipeline <- mq::Pipeline as Pipeline,
    MqTexture <- mq::TextureId as Texture,
    MqBuffer <- mq::BufferId as Buffer,
    MqShader <- mq::ShaderId as Shader
);

impl PartialEq for MqTexture {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for MqTexture {}

/// We would like to be able to hash our textures
impl Hash for MqTexture {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.as_ref().hash(state);
    }
}

/// This trait allows extracting the vertex format out of a type, which can be extremely useful when constructing
/// vertex attributes directly from macros in an automated form
pub trait AsVertexFormat {
    const VERTEX_FORMAT: mq::VertexFormat;
}

macro_rules! impl_as_vertex_format {
    ($($ty:ty => $format:ident),* $(,)?) => {
        $(
            impl AsVertexFormat for $ty {
                const VERTEX_FORMAT: mq::VertexFormat = mq::VertexFormat::$format;
            }
        )*
    };
}

impl_as_vertex_format! {
    u8 => Byte1,
    [u8; 2] => Byte2,
    [u8; 3] => Byte3,
    [u8; 4] => Byte4,

    u16 => Short1,
    [u16; 2] => Short2,
    [u16; 3] => Short3,
    [u16; 4] => Short4,

    u32 => Int1,
    [u32; 2] => Int2,
    [u32; 3] => Int3,
    [u32; 4] => Int4,

    f32 => Float1,
    [f32; 2] => Float2,
    [f32; 3] => Float3,
    [f32; 4] => Float4,
}

/// Conceptually the same as [`AsVertexFormat`], but for uniform types
pub trait AsUniformFormat {
    const UNIFORM_FORMAT: mq::UniformType;
}

macro_rules! impl_as_uniform_format {
    ($($ty:ty => $format:ident),* $(,)?) => {
        $(
            impl AsUniformFormat for $ty {
                const UNIFORM_FORMAT: mq::UniformType = mq::UniformType::$format;
            }
        )*
    };
}

pub type UVec2 = [f32; 2];
pub type UVec3 = [f32; 3];
pub type UVec4 = [f32; 4];

pub type UIVec2 = [u32; 2];
pub type UIVec3 = [u32; 3];
pub type UIVec4 = [u32; 4];

pub type UMat4 = [f32; 16];

impl_as_uniform_format! {
    f32 => Float1,
    UVec2 => Float2,
    UVec3 => Float3,
    UVec4 => Float4,

    u32 => Int1,
    UIVec2 => Int2,
    UIVec3 => Int3,
    UIVec4 => Int4,

    UMat4 => Mat4,
}

/// A special uniform type that allows marking texture slots in uniforms. It doesn't change the internal size of
/// the uniform (which is perfect), but still allows treating the fields as if they're real entries in macros.
pub type TextureSlot = PhantomData<()>;

/// A trait that allows extracting data from a struct of unfiroms without any hassle.
///
/// Once again, it is recommended that you use the [`derive(Uniforms)`] macro here as well, since a lot of the
/// hassle comes from the neccessity to manually specify all types, values and so on.
pub trait Uniforms: bytemuck::Pod + bytemuck::Zeroable {
    /// The texture slots used by these uniforms
    const TEXTURES: &[&str];

    /// The uniform slots used by this pipeline
    fn uniforms() -> Vec<mq::UniformDesc>;
}

/// A vertex is a primitive type that is zeroable (supports default values) and can be converted into bytes.
///
/// The recommended approach of implementing it is using the `#[derive(Vertex)]` macro.
pub trait Vertex: bytemuck::Pod + bytemuck::Zeroable {
    const STEP_MODE: mq::VertexStep = mq::VertexStep::PerVertex;

    const ATTRIBUTES: &[mq::VertexAttribute];
}

/// Compute a buffer layout for this vertex type, using its step mode information and size known at compile time
const fn get_buffer_layout<V: Vertex>() -> mq::BufferLayout {
    mq::BufferLayout {
        stride: std::mem::size_of::<V>() as _,
        step_func: V::STEP_MODE,
        step_rate: 1,
    }
}

/// An indice type for meshes (hardcoded to a 32 bits unsigned integer)
pub type Indice = u32;

/// A growable CPU mesh. Highly useful for merging geometries
pub struct DynMeshCPU<V: Vertex> {
    vertices: Vec<V>,
    indices: Vec<Indice>,

    /// The current index of all indices. This is used when adding geometry, because the user doesn't need to manually
    /// increment their mesh indices - this is the work of our mesh. The current indice is the current **free**
    /// index for the next mesh
    current_indice: Indice,
}

impl<V: Vertex> Default for DynMeshCPU<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Vertex> DynMeshCPU<V> {
    pub fn new() -> Self {
        Self::with_capacity(2, 4)
    }

    /// Create a new dynamic mesh with the provided amount of verticies/indices already preallocated.
    /// This is THE preferred way of constructing meshes (especially for efficiency purposes)
    pub fn with_capacity(vertices: usize, indices: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(vertices),
            indices: Vec::with_capacity(indices),
            current_indice: 0,
        }
    }

    /// Add the provided geometry to this mesh. It's important that both vectors
    /// should be non-zero, or else it will panic
    pub fn add_geometry(
        &mut self,
        mut vertices_mut: impl AsMut<[V]>,
        mut indices_mut: impl AsMut<[Indice]>,
    ) {
        let vertices = vertices_mut.as_mut();
        let indices = indices_mut.as_mut();

        assert!(!vertices.is_empty(), "Can't add zero vertices to a mesh");
        assert!(!indices.is_empty(), "Can't add zero indices to a mesh");

        // First we get the maximum index from the provided indices vector.
        // If for example the indices are [0, 1, 2, 1, 2, 3], then this should be 3
        let max_incoming_ind = *indices.iter().max().unwrap();

        // Now, we're going to increment ALL indices in this vector by our current_indice.
        // This makes sure that these new indices (relative to the current mesh) are correctly relative to ours.
        // If our current mesh is [0, 1, 2, 1, 2, 3], current_index = 4
        // And the incoming mesh is [0, 1, 2]...
        // Then, we increment the incoming mesh to [4+0, 4+1, 4+2] -> [4, 5, 6] (Doesn't interlap)
        for ind in indices.iter_mut() {
            *ind += self.current_indice;
        }

        // Of course we now have to increment the current indice, so it doesn't clash.
        // It's important to add 1 at the end, because if not - our new incoming mesh will always use the last
        // mesh vertex as its first one.
        self.current_indice += max_incoming_ind + 1;

        // Now we can add these to our mesh
        self.vertices.extend_from_slice(vertices);
        self.indices.extend_from_slice(indices);
    }

    /// Add this mesh geometry to this one
    pub fn add_mesh(&mut self, mesh: DynMeshCPU<V>) {
        self.add_geometry(mesh.vertices, mesh.indices);
    }

    /// Get a vertex slice of this mesh
    pub fn get_vertices(&self) -> &[V] {
        &self.vertices
    }

    /// Get an index slice of this mesh
    pub fn get_indices(&self) -> &[Indice] {
        &self.indices
    }

    /// Return the amount of vertex elements there are
    pub fn vertex_elements(&self) -> usize {
        self.vertices.len()
    }

    /// Return the amount of index elements there are
    pub fn index_elements(&self) -> usize {
        self.indices.len()
    }

    /// Check if this mesh is empty (i.e. doesn't contain any vertices)
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() && self.indices.is_empty()
    }
}

/// Extremely similar to a dynamic mesh, but this one doesn't grow. Instead it allocates 2 large, sized
/// arrays and maintains them instead
pub struct StaticMeshCPU<V: Vertex, const VS: usize, const IS: usize> {
    vertices: Box<[V; VS]>,
    indices: Box<[Indice; IS]>,

    /// The length of the vertex array. Because a static mesh doesn't grow and instead maintains a single large
    /// pool of geometry - this pointer helps track the current *free* vertex location.
    ///
    /// The great performance boost is the fact that resetting a mesh means simply setting this pointer to 0, without
    /// zeroting anything whatsoever
    vertex_len: usize,

    /// The same thing, but for the index array
    index_len: usize,

    /// The current index of all indices. This is used when adding geometry, because the user doesn't need to manually
    /// increment their mesh indices - this is the work of our mesh. The current indice is the current **free**
    /// index for the next mesh
    current_indice: Indice,
}

impl<V: Vertex, const VS: usize, const IS: usize> Default for StaticMeshCPU<V, VS, IS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Vertex, const VS: usize, const IS: usize> StaticMeshCPU<V, VS, IS> {
    pub fn new() -> Self {
        Self {
            vertices: Box::new([V::zeroed(); VS]),
            indices: Box::new([0; IS]),

            vertex_len: 0,
            index_len: 0,
            current_indice: 0,
        }
    }

    /// Check if the provided dynamic mesh fits this static mesh
    pub fn mesh_fits(&self, mesh: &DynMeshCPU<V>) -> bool {
        self.geometry_fits(&mesh.vertices, &mesh.indices)
    }

    /// Check whether the provided geometry can even fit inside this static mesh
    pub fn geometry_fits(&self, veritices: &[V], indices: &[Indice]) -> bool {
        (veritices.len() <= (VS - self.vertex_len)) && (indices.len() <= (IS - self.index_len))
    }

    /// Add the provided geometry to this mesh. It's important that both vectors
    /// should be non-zero, or else it will panic
    pub fn add_geometry(
        &mut self,
        mut vertices_mut: impl AsMut<[V]>,
        mut indices_mut: impl AsMut<[Indice]>,
    ) {
        let vertices = vertices_mut.as_mut();
        let indices = indices_mut.as_mut();

        assert!(!vertices.is_empty(), "Can't add zero vertices to a mesh");
        assert!(!indices.is_empty(), "Can't add zero indices to a mesh");

        assert!(
            self.geometry_fits(vertices, indices),
            "Can't fit the geometry: no place left"
        );

        let new_vertex_len = vertices.len();
        let new_index_len = indices.len();

        // First we get the maximum index from the provided indices vector.
        // If for example the indices are [0, 1, 2, 1, 2, 3], then this should be 3
        let max_incoming_ind = *indices.iter().max().unwrap();

        // Now, we're going to increment ALL indices in this vector by our current_indice.
        // This makes sure that these new indices (relative to the current mesh) are correctly relative to ours.
        // If our current mesh is [0, 1, 2, 1, 2, 3], current_index = 4
        // And the incoming mesh is [0, 1, 2]...
        // Then, we increment the incoming mesh to [4+0, 4+1, 4+2] -> [4, 5, 6] (Doesn't interlap)
        for ind in indices.iter_mut() {
            *ind += self.current_indice;
        }

        // Of course we now have to increment the current indice, so it doesn't clash.
        // It's important to add 1 at the end, because if not - our new incoming mesh will always use the last
        // mesh vertex as its first one.
        self.current_indice += max_incoming_ind + 1;

        // Copy our new geometry to our existing geometry (there's a lot of slicing going on...)
        self.vertices[self.vertex_len..self.vertex_len + new_vertex_len].copy_from_slice(vertices);
        self.indices[self.index_len..self.index_len + new_index_len].copy_from_slice(indices);

        // Finally, we must increment our vertex and index lengths
        self.vertex_len += new_vertex_len;
        self.index_len += new_index_len;
    }

    /// Add this mesh geometry to this one
    pub fn add_mesh(&mut self, mesh: DynMeshCPU<V>) {
        self.add_geometry(mesh.vertices, mesh.indices);
    }

    /// Get a vertex slice of this mesh. It will only return the actual used slice (not the entire unused capacity)
    pub fn get_vertices(&self) -> &[V] {
        &self.vertices[..self.vertex_len]
    }

    /// Essentially the same as [`get_vertices`]
    pub fn get_indices(&self) -> &[Indice] {
        &self.indices[..self.index_len]
    }

    /// Reset this mesh by "clearing out" all its geometry. This operation is super cheap, as it simply moves
    /// the pointers and doesn't do anything else.
    pub fn reset(&mut self) {
        self.index_len = 0;
        self.vertex_len = 0;

        self.current_indice = 0;
    }

    /// Return the amount of vertex elements there are
    pub fn vertex_elements(&self) -> usize {
        self.vertex_len
    }

    /// Return the amount of index elements there are
    pub fn index_elements(&self) -> usize {
        self.index_len
    }

    /// Check if this mesh is empty (i.e. doesn't contain any vertices or indices)
    pub fn is_empty(&self) -> bool {
        self.vertex_len == 0 || self.index_len == 0
    }
}

// TODO: We already have dynamic and static meshes. Both however use the heap to allocate their geometry, which
// TODO: isn't ideal in cases like 2D, where we would like to quickly push geometry without any allocations
// TODO: whatsoever. And this IS possible, if we use the stack instead for simple operations!
// TODO:
// TODO: Overall, just giving out some ideas for the future.

/// A quick macro for constructing dynamic meshes:
/// ```ignore
///
/// // This example assumes that the VertexTy type has a `new` constructor that takes 2 arguments: `x` and `y`
/// let q_mesh = make_mesh!(
///     VertexTy,
///     [(0, 1), (-0.5, -1), (0.5, -1)],
///     [0, 1, 2]
/// );
/// ```
///
/// First argument is the vertex type, then an array of vertex argument and finally the array of indices.
///
/// An argument can be supplied right after the vertex type, which will specify the constructor to use. By default
/// it's `new`
#[macro_export]
macro_rules! make_mesh {
    ($vertex:ident, $constructor:ident, [$(($($item:expr), *)), * $(,)?], [$($ind:expr), * $(,)?]) => {
        {
            let mut vertices = [$( $vertex::$constructor($($item), *) ), *];
            let mut indices = [$($ind), *];

            let mut mesh: $crate::DynMeshCPU<$vertex> = {
                $crate::DynMeshCPU::with_capacity(vertices.len(), indices.len())
            };

            mesh.add_geometry(&mut vertices, &mut indices);

            mesh
        }
    };
    ($vertex:ident, [$(($($item:expr), *)), * $(,)?], [$($ind:expr), * $(,)?]) => {
        make_mesh!($vertex, new, [$(($($item), *)), *], [$($ind), *])
    };
}

// We're going to make it easy to directly merge another mesh geometry with **this** one
impl<V: Vertex> AddAssign for DynMeshCPU<V> {
    fn add_assign(&mut self, rhs: Self) {
        self.add_mesh(rhs);
    }
}

/// A dynamic GPU mesh. The purpose of this mesh is to be *dynamic*, it doesn't care about specific sizes and it's
/// highly inefficient for meshes that change frequently. It's perfect for static geometry which you preload
/// only once (for example when generating maps once and uploading them to the GPU), BUT, it absolutely
/// should be used in any other contexts, as it reallocates the entire buffer all over again on every new
/// mesh update.
#[derive(Clone)]
pub struct DynMeshGPU<V: Vertex> {
    vertex_buffer: Buffer<V>,
    index_buffer: Buffer<Indice>,

    vertex_elements: usize,
    index_elements: usize,
}

impl<V: Vertex> DynMeshGPU<V> {
    /// Create a new GPU mesh from the provided CPU mesh
    pub(super) fn new(
        backend: &mut dyn mq::RenderingBackend,
        sender: Sender<CleanupObjectMessage>,
        mesh: &DynMeshCPU<V>,
    ) -> Self {
        let (vertex_buffer, index_buffer) = Self::make_mesh_buffers(backend, sender, mesh);

        let vertex_elements = mesh.vertex_elements();
        let index_elements = mesh.index_elements();

        Self {
            vertex_buffer,
            index_buffer,

            vertex_elements,
            index_elements,
        }
    }

    /// Get the vertex buffer of this GPU mesh
    pub fn get_vertex_buffer(&self) -> &Buffer<V> {
        &self.vertex_buffer
    }

    /// Get the index buffer of this GPU mesh
    pub fn get_index_buffer(&self) -> &Buffer<Indice> {
        &self.index_buffer
    }

    pub fn vertex_elements(&self) -> usize {
        self.vertex_elements
    }

    pub fn index_elements(&self) -> usize {
        self.index_elements
    }

    /// Create GPU buffers (vertex and index) and return them.
    /// The first buffer is a vertex buffer, and the second one is an index buffer
    fn make_mesh_buffers(
        backend: &mut dyn mq::RenderingBackend,
        sender: Sender<CleanupObjectMessage>,
        mesh: &DynMeshCPU<V>,
    ) -> (Buffer<V>, Buffer<Indice>) {
        let vertex_buffer = Buffer::new(
            backend,
            sender.clone(),
            mq::BufferUsage::Immutable,
            BufferInit::WithData(mesh.get_vertices()),
        );

        let index_buffer = Buffer::new(
            backend,
            sender,
            mq::BufferUsage::Immutable,
            BufferInit::WithData(mesh.get_indices()),
        );

        (vertex_buffer, index_buffer)
    }
}

/// This trait describes all possible buffer types that can be used in opengl.
///
/// There are only 2 however: vertex and index buffers
pub trait BufferObjectType: Copy {
    const BUFFER_OBJECT_TYPE: mq::BufferType;
}

// We're going to make it so every single type that implements the Vertex trait will be automatically recognised as
// a vertex object type in buffers
impl<V: Vertex> BufferObjectType for V {
    const BUFFER_OBJECT_TYPE: mq::BufferType = mq::BufferType::VertexBuffer;
}

// For indices however - it's an index buffer
impl BufferObjectType for Indice {
    const BUFFER_OBJECT_TYPE: mq::BufferType = mq::BufferType::IndexBuffer;
}

/// Buffer initialisation settings. Currently there are 2 ways of initialising buffers:
/// 1. With data (and thus the size will be automatically calculated based on the item size),
/// 2. Empty (with provided buffer size of **items**)
pub enum BufferInit<'a, T: BufferObjectType> {
    /// Create a buffer from a slice of items
    WithData(&'a [T]),

    /// Create an empty buffer with the provided capacity
    Empty(usize),
}

impl<'a, T: BufferObjectType> BufferInit<'a, T> {
    fn into_src(self) -> mq::BufferSource<'a> {
        match self {
            Self::WithData(data) => mq::BufferSource::slice(data),
            Self::Empty(size) => mq::BufferSource::empty::<T>(size),
        }
    }
}

/// A buffer containing arrays of provided type
pub struct Buffer<T: BufferObjectType> {
    buffer: MqBuffer,

    _ty: PhantomData<T>,
}

impl<T: BufferObjectType> Buffer<T> {
    pub(super) fn new(
        backend: &mut dyn mq::RenderingBackend,
        sender: Sender<CleanupObjectMessage>,
        usage: mq::BufferUsage,
        init: BufferInit<T>,
    ) -> Self {
        let buffer = backend.new_buffer(T::BUFFER_OBJECT_TYPE, usage, init.into_src());

        let buffer = MqBuffer::new(buffer, sender);

        Self {
            buffer,

            _ty: PhantomData,
        }
    }

    /// Write to this buffer a slice of its data under the provided offset (which is measured not in bytes but
    /// in ENTRIES). Meaning that an offset of 1 means an offset of 1 T, not 1 byte.
    ///
    /// This method is used internally by the graphics context
    pub(super) fn write(&self, backend: &mut dyn mq::RenderingBackend, data: &[T]) {
        backend.buffer_update(*self.buffer.0, mq::BufferSource::slice(data));
    }

    /// Get the internal miniquad buffer ID
    pub fn id(&self) -> &mq::BufferId {
        &self.buffer.0
    }
}

impl<T: BufferObjectType> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            _ty: PhantomData,
        }
    }
}

/// A simple shader module. In the future some pre-processing should take place
pub struct Shader<U: Uniforms> {
    shader: MqShader,

    _p: PhantomData<U>,
}

impl<U: Uniforms> Clone for Shader<U> {
    fn clone(&self) -> Self {
        Self {
            shader: self.shader.clone(),
            _p: PhantomData,
        }
    }
}

impl<U: Uniforms> Shader<U> {
    /// Create a new shader module from this source
    pub(super) fn new(
        backend: &mut dyn mq::RenderingBackend,
        sender: Sender<CleanupObjectMessage>,
        shader_src: mq::ShaderSource,
    ) -> Result<Self, mq::ShaderError> {
        let images: Vec<String> = U::TEXTURES.iter().map(|s| (*s).to_owned()).collect();
        let uniforms = U::uniforms();

        let shader = backend.new_shader(
            shader_src,
            mq::ShaderMeta {
                uniforms: mq::UniformBlockLayout { uniforms },
                images,
            },
        )?;

        Ok(Self {
            shader: MqShader::new(shader, sender),

            _p: PhantomData,
        })
    }

    /// Get the internal miniquad shader ID
    pub fn id(&self) -> &mq::ShaderId {
        &self.shader.0
    }
}

/// An extremely simple texture descriptor that allows specifying its format and usage. It is independent from the
/// size
#[derive(Clone)]
pub struct TextureDesc {
    /// The format of this texture
    format: mq::TextureFormat,

    /// The filter of this texture descriptor
    filter: mq::FilterMode,
}

impl Default for TextureDesc {
    fn default() -> Self {
        Self {
            format: mq::TextureFormat::RGBA8,
            filter: mq::FilterMode::Linear,
        }
    }
}

impl TextureDesc {
    pub fn new(format: mq::TextureFormat, filter: mq::FilterMode) -> Self {
        Self { format, filter }
    }

    /// Turn this minimal descriptor into a full texture parameter set
    pub fn to_params(&self, width: u32, height: u32) -> mq::TextureParams {
        mq::TextureParams {
            format: self.format,
            min_filter: self.filter,
            mag_filter: self.filter,
            kind: mq::TextureKind::Texture2D,
            wrap: mq::TextureWrap::Repeat,
            mipmap_filter: mq::MipmapFilterMode::None,
            width,
            height,
            allocate_mipmaps: false,
            sample_count: 1,
        }
    }
}

/// An owned texture abstraction over wgpu's Texture. This one is a bit simpler to reason about and manipulate.
#[derive(Clone)]
pub struct Texture {
    texture: MqTexture,

    width: u32,
    height: u32,

    access: mq::TextureAccess,
    desc: TextureDesc,
}

impl Eq for Texture {}
impl PartialEq for Texture {
    fn eq(&self, other: &Self) -> bool {
        self.texture == other.texture
    }
}

impl Hash for Texture {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.texture.hash(state);
    }
}

impl Texture {
    /// Create a new texture, optionally with provided pixel data
    pub(super) fn new(
        backend: &mut dyn mq::RenderingBackend,
        sender: Sender<CleanupObjectMessage>,
        access: mq::TextureAccess,
        data: Option<&[u8]>,
        width: u32,
        height: u32,
        desc: &TextureDesc,
    ) -> Self {
        let texture = Self::make_texture(backend, sender, data, desc, access, width, height);

        Self {
            texture,
            width,
            height,

            access,
            desc: desc.clone(),
        }
    }

    /// Create a pure, white-pixel texture, which you can only use a texture attachment
    pub(super) fn white(
        backend: &mut dyn mq::RenderingBackend,
        sender: Sender<CleanupObjectMessage>,
    ) -> Self {
        let data = [255, 255, 255, 255];
        let (width, height) = (1, 1);
        let desc = TextureDesc::new(mq::TextureFormat::RGBA8, mq::FilterMode::Linear);

        Self::new(
            backend,
            sender,
            mq::TextureAccess::Static,
            Some(&data),
            width,
            height,
            &desc,
        )
    }

    fn make_texture(
        backend: &mut dyn mq::RenderingBackend,
        sender: Sender<CleanupObjectMessage>,
        data: Option<&[u8]>,
        desc: &TextureDesc,
        access: mq::TextureAccess,
        width: u32,
        height: u32,
    ) -> MqTexture {
        let texture = backend.new_texture(
            access,
            match data {
                Some(data) => mq::TextureSource::Bytes(data),
                None => mq::TextureSource::Empty,
            },
            desc.to_params(width, height),
        );

        MqTexture::new(texture, sender)
    }

    /// Resize this texture to a new size. Attention: this will create a new empty texture
    pub(super) fn resize(
        &mut self,
        backend: &mut dyn mq::RenderingBackend,
        new_width: u32,
        new_height: u32,
    ) {
        assert!(new_width > 0);
        assert!(new_height > 0);

        self.width = new_width;
        self.height = new_height;

        backend.texture_resize(*self.texture.0, self.width, self.height, None);
    }

    /// Update the entire or optionally a specific region of the texture with the provided data.
    pub(super) fn update(
        &mut self,
        backend: &mut dyn mq::RenderingBackend,
        data: &[u8],
        region: Option<(u32, u32, u32, u32)>,
    ) {
        match region {
            Some(rect) => {
                let (x, y, w, h) = rect;
                let (x, y, w, h) = (x as i32, y as i32, w as i32, h as i32);
                backend.texture_update_part(*self.texture.0, x, y, w, h, data);
            }
            None => {
                backend.texture_update(*self.texture.0, data);
            }
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Get the internal miniquad texture ID
    pub fn id(&self) -> &mq::TextureId {
        &self.texture.0
    }
}

/// A trait that describes the render target configuration of a pipeline
pub trait RenderTargetConfig {
    /// Whether to include a depth texture to this pipeline
    const DEPTH: bool;

    /// Whether to write depth to the depth attachment (if present)
    const DEPTH_WRITE: bool = true;

    /// Color (or other) targets to which this pipeline can write
    const COLOR: &[(Option<mq::TextureFormat>, Option<mq::BlendState>)];
}

/// A render pipeline for the provided vertex type. It already allocates all necessary bindings
pub struct Pipeline<V: Vertex, U: Uniforms> {
    pipeline: MqPipeline,
    _shader: Shader<U>,

    _v: PhantomData<V>,
}

impl<V: Vertex, U: Uniforms> Pipeline<V, U> {
    /// Create a new render pipeline from the provided config, framebuffer and shader
    pub(super) fn new(
        backend: &mut dyn mq::RenderingBackend,
        sender: Sender<CleanupObjectMessage>,
        shader: &Shader<U>,
        params: mq::PipelineParams,
    ) -> Self {
        let pipeline = backend.new_pipeline(
            &[get_buffer_layout::<V>()],
            V::ATTRIBUTES,
            *shader.id(),
            params,
        );
        let pipeline = MqPipeline::new(pipeline, sender);

        Self {
            pipeline,
            _shader: shader.clone(),

            _v: PhantomData,
        }
    }

    /// Get the internal miniquad pipeline handle
    pub fn id(&self) -> &mq::Pipeline {
        &self.pipeline.0
    }
}

/// This is a STUPID workaround for types that don't implement cloning
pub trait Clonable {
    fn clone(&self) -> Self;
}

impl Clonable for mq::PassAction {
    fn clone(&self) -> Self {
        match self {
            Self::Nothing => Self::Nothing,
            Self::Clear {
                color,
                depth,
                stencil,
            } => Self::Clear {
                color: *color,
                depth: *depth,
                stencil: *stencil,
            },
        }
    }
}

/// A render target describes where to render all render-pass operations to. Either to the screen (default
/// framebuffer) or to an offscreen texture.
pub enum RenderTarget<'a> {
    Screen,
    Offscreen(&'a Texture),
}

/// Bindings is a structure that contains **bound** vertex buffer, index buffer and textures in different slots. It's required to
/// use this structure when rendering.
///
/// Note that you can absolutely reuse this structure, as this will result in less heap allocations for texture slots
pub struct Bindings<V: Vertex, U: Uniforms> {
    vertex_buffer: Option<MqBuffer>,
    index_buffer: Option<MqBuffer>,
    textures: Vec<Option<MqTexture>>,

    _v: PhantomData<V>,
    _u: PhantomData<U>,
}

impl<V: Vertex, U: Uniforms> Default for Bindings<V, U> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Vertex, U: Uniforms> Bindings<V, U> {
    pub fn new() -> Self {
        Self {
            vertex_buffer: None,
            index_buffer: None,
            textures: vec![None; U::TEXTURES.len()],

            _v: PhantomData,
            _u: PhantomData,
        }
    }

    /// Reset the bindings
    pub fn reset(&mut self) {
        self.vertex_buffer = None;
        self.index_buffer = None;

        for ind in 0..self.textures.len() {
            self.textures[ind] = None;
        }
    }

    /// Se the current vertex buffer
    pub fn set_vertex_buffer(&mut self, vertex_buffer: &Buffer<V>) {
        self.vertex_buffer = Some(vertex_buffer.buffer.clone());
    }

    /// Set the current index buffer
    pub fn set_index_buffer(&mut self, index_buffer: &Buffer<Indice>) {
        self.index_buffer = Some(index_buffer.buffer.clone());
    }

    /// Set the provided texture into the slot
    pub fn set_texture(&mut self, slot: usize, texture: &Texture) {
        self.textures[slot] = Some(texture.texture.clone());
    }

    /// Convert these bindings into miniquad bindings. Don't do this frequently though, as this will result
    /// in some heap allocations
    pub(super) fn as_bindings(&self) -> mq::Bindings {
        let vertex_buffers = vec![
            *self
                .vertex_buffer
                .as_ref()
                .expect("No vertex buffer supplied")
                .0,
        ];

        let index_buffer = *self
            .index_buffer
            .as_ref()
            .expect("No index buffer supplied")
            .0;

        let images = self
            .textures
            .iter()
            .enumerate()
            .map(|(ind, texture)| {
                *texture
                    .as_ref()
                    .unwrap_or_else(|| panic!("Texture {ind} ({}) not supplied", U::TEXTURES[ind]))
                    .0
            })
            .collect();

        mq::Bindings {
            vertex_buffers,
            index_buffer,
            images,
        }
    }
}

/// A render pass describes a render action with provided set of data (pipeline, uniforms, bindings and so on)
pub struct RenderPass<V: Vertex, U: Uniforms> {
    pub(super) pass_action: mq::PassAction,

    /// Has the render pass started?
    has_started: Cell<bool>,

    /// Was the pipeline specified?
    has_pipeline: Cell<bool>,

    /// Have the bindings been given?
    has_bindings: Cell<bool>,

    /// Have the uniforms been given?
    has_uniforms: Cell<bool>,

    _v: PhantomData<V>,
    _u: PhantomData<U>,
}

impl<V: Vertex, U: Uniforms> RenderPass<V, U> {
    pub(super) fn new(pass_action: mq::PassAction) -> Self {
        Self {
            pass_action,

            has_started: Cell::new(false),
            has_pipeline: Cell::new(false),
            has_bindings: Cell::new(false),
            has_uniforms: Cell::new(false),

            _v: PhantomData,
            _u: PhantomData,
        }
    }

    /// This render pass has been started
    pub(super) fn mark_has_started(&self) {
        assert!(
            !self.has_started.replace(true),
            "Can't start the render pass multiple times"
        );
    }

    fn assert_has_started(&self) {
        assert!(
            self.has_started.get(),
            "The render pass hasn't started, can't perform operations"
        );
    }

    /// This render pass has pipeline specified
    pub(super) fn mark_has_pipeline(&self) {
        self.assert_has_started();
        self.has_pipeline.set(true);
    }

    /// This render pass has bindings specified
    pub(super) fn mark_has_bindings(&self) {
        self.assert_has_started();
        assert!(
            self.has_pipeline.get(),
            "Can't apply bindings without first applying the pipeline"
        );

        self.has_bindings.set(true);
    }

    /// This render pass has uniforms specified
    pub(super) fn mark_has_uniforms(&self) {
        self.assert_has_started();
        assert!(
            self.has_pipeline.get(),
            "Can't apply uniforms without first applying the pipeline"
        );

        self.has_uniforms.set(true);
    }

    /// Validate this render pass and in case of a mismatch - panic
    pub(super) fn validate(&self) {
        self.assert_has_started();

        assert!(
            self.has_pipeline.get(),
            "No pipeline provided in the render pass"
        );
        assert!(
            self.has_bindings.get(),
            "No bindings provided in the render pass"
        );
        assert!(
            self.has_uniforms.get(),
            "No uniforms provided in the render pass"
        );
    }
}

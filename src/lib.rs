extern crate miniquad as mq;

use crossbeam::channel::{Receiver, Sender};
use std::cell::{RefCell, RefMut};

mod objects;

pub use macros::*;
pub use objects::*;

/// The graphics context of the application. ONLY initialised after startup
///
/// You might be questioning: *Why do we need to put all these graphics methods here, and not on the objects themselves?*
/// The reasoning behind this is: it's easier to batch operations! If most of these operations were performed individually
/// by every single object - it would be difficult to batch them. But a single centralized entity can batch all of
/// these easily.
pub struct GraphicsContext {
    backend: RefCell<Box<dyn mq::RenderingBackend>>,

    cleanup_sender: Sender<CleanupObjectMessage>,
    cleanup_receiver: Receiver<CleanupObjectMessage>,
}

impl GraphicsContext {
    /// Create a new Graphics context
    ///
    /// # Safety
    /// This operation is 100% safe, BUT, it should ONLY be called when the miniquad context is initialised.
    /// In any other case this operation will panic.
    pub fn new(backend: Box<dyn mq::RenderingBackend>) -> Self {
        let (cleanup_sender, cleanup_receiver) = crossbeam::channel::unbounded();

        Self {
            backend: RefCell::new(backend),

            cleanup_sender,
            cleanup_receiver,
        }
    }

    pub fn backend_mut(&self) -> RefMut<'_, dyn mq::RenderingBackend + 'static> {
        RefMut::map(self.backend.borrow_mut(), |backend| backend.as_mut())
    }

    /// Clear the current frame
    pub fn clear(
        &self,
        color: Option<(f32, f32, f32, f32)>,
        depth: Option<f32>,
        stencil: Option<i32>,
    ) {
        self.backend_mut().clear(color, depth, stencil);
    }

    /// Present the current surface texture
    pub fn present(&self) {
        self.backend_mut().commit_frame();
    }

    /// Create a new buffer array for the provided type and size (size in item count)
    pub fn make_buffer<T: BufferObjectType>(
        &self,
        usage: mq::BufferUsage,
        init: BufferInit<T>,
    ) -> Buffer<T> {
        Buffer::new(
            &mut *self.backend_mut(),
            self.cleanup_sender.clone(),
            usage,
            init,
        )
    }

    /// Write to a buffer array the provided slice of items under the specified offset
    pub fn write_buffer<T: BufferObjectType>(&self, buffer: &Buffer<T>, data: &[T]) {
        buffer.write(&mut *self.backend_mut(), data);
    }

    /// Create a new render pipeline from the provided configuration (vertex type, render target config,
    /// pipeline config, bind group layouts and the shader itself)
    ///
    /// The returned pipelines are HIGHLY specific.
    pub fn make_pipeline<V: Vertex, U: Uniforms>(
        &self,
        shader: &Shader<U>,
        params: mq::PipelineParams,
    ) -> Pipeline<V, U> {
        Pipeline::new(
            &mut *self.backend_mut(),
            self.cleanup_sender.clone(),
            shader,
            params,
        )
    }

    /// Create and compile a new shader from the provided GLSL shader source
    pub fn make_shader_glsl<U: Uniforms>(
        &self,
        vertex: &str,
        fragment: &str,
    ) -> Result<Shader<U>, mq::ShaderError> {
        Shader::new(
            &mut *self.backend_mut(),
            self.cleanup_sender.clone(),
            mq::ShaderSource::Glsl { vertex, fragment },
        )
    }

    /// Create and compile a new shader from the provided Metal shader source
    pub fn make_shader_metal<U: Uniforms>(
        &self,
        program: &str,
    ) -> Result<Shader<U>, mq::ShaderError> {
        Shader::new(
            &mut *self.backend_mut(),
            self.cleanup_sender.clone(),
            mq::ShaderSource::Msl { program },
        )
    }

    /// Create a new texture with optional data
    pub fn make_texture(
        &self,
        data: Option<&[u8]>,
        width: u32,
        height: u32,
        desc: TextureDesc,
    ) -> Texture {
        Texture::new(
            &mut *self.backend_mut(),
            self.cleanup_sender.clone(),
            mq::TextureAccess::Static,
            data,
            width,
            height,
            &desc,
        )
    }

    /// Make a GPU mesh from the provided CPU mesh
    pub fn make_mesh_gpu<V: Vertex>(&self, mesh: &DynMeshCPU<V>) -> DynMeshGPU<V> {
        DynMeshGPU::new(&mut *self.backend_mut(), self.cleanup_sender.clone(), mesh)
    }

    /// Create a new render pass
    pub fn make_render_pass<V: Vertex, U: Uniforms>(
        &self,
        pass_action: mq::PassAction,
    ) -> RenderPass<V, U> {
        RenderPass::new(pass_action)
    }

    /// Update the provided texture either fully or partially with the provided data
    pub fn texture_update(
        &self,
        texture: &mut Texture,
        data: &[u8],
        rect: Option<(u32, u32, u32, u32)>,
    ) {
        texture.update(&mut *self.backend_mut(), data, rect);
    }

    /// Resize the provided texture to the provided size.
    ///
    /// Important: the resized texture will not automatically update its contents
    pub fn texture_resize(&self, texture: &mut Texture, new_width: u32, new_height: u32) {
        texture.resize(&mut *self.backend_mut(), new_width, new_height);
    }

    /// Begin render pass
    pub fn begin_render_pass<V: Vertex, U: Uniforms>(&self, rpass: &RenderPass<V, U>) {
        rpass.mark_has_started();

        self.backend_mut()
            .begin_default_pass(rpass.pass_action.clone());
    }

    /// Apply the provided pipeline to the render pass
    pub fn apply_pipeline<V: Vertex, U: Uniforms>(
        &self,
        rpass: &RenderPass<V, U>,
        pipeline: &Pipeline<V, U>,
    ) {
        rpass.mark_has_pipeline();

        self.backend_mut().apply_pipeline(pipeline.id());
    }

    /// Apply bindings to the provided render pass (actually, it acts more as a marker than anything)
    pub fn apply_bindings<V: Vertex, U: Uniforms>(
        &self,
        rpass: &RenderPass<V, U>,
        bindings: &Bindings<V, U>,
    ) {
        rpass.mark_has_bindings();

        self.backend_mut().apply_bindings(&bindings.as_bindings());
    }

    /// Apply uniforms to the provided render pass
    pub fn apply_uniforms<V: Vertex, U: Uniforms>(&self, rpass: &RenderPass<V, U>, uniforms: &U) {
        rpass.mark_has_uniforms();

        let uni_bytes = bytemuck::bytes_of(uniforms);
        self.backend_mut()
            .apply_uniforms_from_bytes(uni_bytes.as_ptr(), uni_bytes.len());
    }

    /// Perform a drawing operation on the provided render pass.
    ///
    /// Make sure to use [GraphicsContext::end_render_pass] when you're done entirely (i.e. finished drawing everything)
    pub fn draw<V: Vertex, U: Uniforms>(
        &self,
        rpass: &RenderPass<V, U>,
        base_element: usize,
        num_elements: usize,
        num_instances: Option<usize>,
    ) {
        rpass.validate();
        self.backend_mut().draw(
            base_element.try_into().unwrap(),
            num_elements.try_into().unwrap(),
            num_instances.unwrap_or(1).try_into().unwrap(),
        );
    }

    /// End the provided render pass
    pub fn end_render_pass<V: Vertex, U: Uniforms>(&self, rpass: RenderPass<V, U>) {
        rpass.validate();

        self.backend_mut().end_render_pass();
    }

    /// Get the underlying backend object reference.
    ///
    /// Usually you should avoid it and instead use the API provided here, since this will borrow the current context
    /// mutably and disallow any other operations
    pub fn get_backend(&self) -> RefMut<'_, dyn mq::RenderingBackend + 'static> {
        self.backend_mut()
    }

    /// Perform cleanup on all textures that were dropped. This should be called periodically (not necessarily every frame)
    pub fn perform_gc(&self) {
        let mut backend = self.backend_mut();

        while let Ok(msg) = self.cleanup_receiver.try_recv() {
            match msg {
                CleanupObjectMessage::Buffer(buffer) => backend.delete_buffer(buffer),
                CleanupObjectMessage::Pipeline(pipeline) => backend.delete_pipeline(pipeline),
                CleanupObjectMessage::Shader(shader) => backend.delete_shader(shader),
                CleanupObjectMessage::Texture(texture) => backend.delete_texture(texture),
            }
        }
    }

    /// How many objects are waiting to be cleaned-up
    pub fn gc_len(&self) -> usize {
        self.cleanup_receiver.len()
    }
}

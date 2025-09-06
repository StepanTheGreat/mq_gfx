use bytemuck::{Pod, Zeroable};

use miniquad as mq;

use miniquad::conf::Conf;
use mq_gfx::{
    Bindings, Buffer, BufferInit, DynMeshCPU, GraphicsContext, Pipeline, Uniforms, Vertex, make_mesh
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Vertex)]
#[step_mode(per_vertex)]
struct MyVertex {
    position: [f32; 2],
    color: [f32; 3]
}

impl MyVertex {
    /// We will create this constructor to simplify making a triangle using the [make_mesh] macro
    fn new(position: [f32; 2], color: [f32; 3]) -> Self {
        Self {
            position,
            color
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Uniforms)]
struct MyUniforms;

const SHADER_VERT: &'static str = "#version 300 es

precision mediump float;

in vec2 position;
in vec3 color;

out vec3 outColor;

void main() {
    gl_Position = vec4(position, 0.0, 1.0);
    outColor = color;
}
";
const SHADER_FRAG: &'static str = "#version 300 es

precision mediump float;

in vec3 outColor;

void main() {
    gl_FragColor = vec4(outColor, 1.0);
}
";

/// A simple triangle mesh constructor
fn triangle_mesh(size: f32) -> DynMeshCPU<MyVertex> {
    make_mesh!(
        // Our vertex type
        MyVertex,

        // Our verticies
        [
            ([0.0, size], [1.0, 0.0, 0.0]),
            ([-size, -size], [0.0, 1.0, 0.0]),
            ([size, -size], [0.0, 0.0, 1.0])
        ],

        // Our indices
        [0, 1, 2]
    )
}

/// Our basic triangle app
struct TriangleApp {
    gfx: GraphicsContext,
    pipeline: Pipeline<MyVertex, MyUniforms>,
    
    buffer_vert: Buffer<MyVertex>,
    buffer_ind: Buffer<u32>
}

impl TriangleApp {
    fn new(backend: Box<dyn mq::RenderingBackend>) -> Self {
        let gfx = GraphicsContext::new(backend);

        // Create our shader. Don't worry, the pipeline will keep it alive
        let shader = gfx.make_shader_glsl(SHADER_VERT, SHADER_FRAG).unwrap();

        // Create our pipeline using our shader and default pipeline parameters
        let pipeline = gfx.make_pipeline(&shader, mq::PipelineParams::default());

        // Create our mesh. Let's put a size of 0.5
        let mesh = triangle_mesh(0.5);

        // Create and initialize an immutable vertex buffer with the vertices of our mesh
        let buffer_vert = gfx.make_buffer(
            mq::BufferUsage::Immutable, 
            BufferInit::WithData(mesh.get_vertices())
        );

        // Same thing, but for the indices of our mesh
        let buffer_ind = gfx.make_buffer(
            mq::BufferUsage::Immutable, 
            BufferInit::WithData(mesh.get_indices())
        );

        Self {
            gfx,
            pipeline,
            
            buffer_vert,
            buffer_ind
        }
    }
}

impl mq::EventHandler for TriangleApp {
    fn draw(&mut self) {

        // Clear the screen
        self.gfx.clear(Some((0.0, 0.0, 0.0, 1.0)), None, None);

        // Create our bindings. These don't have to be created every frame, this is just of simplicity
        let mut bindings = Bindings::new();

        // Set our vertex buffer
        bindings.set_vertex_buffer(&self.buffer_vert);

        // Set our index buffer
        bindings.set_index_buffer(&self.buffer_ind);

        // Create a new render pass
        let rpass = self.gfx.make_render_pass(mq::PassAction::Nothing);

        // Begin the render pass
        self.gfx.begin_render_pass(&rpass);
        
        // Apply our pipeline
        self.gfx.apply_pipeline(&rpass, &self.pipeline);
        
        // Apply our bindings
        self.gfx.apply_bindings(&rpass, &bindings);

        // Even though we don't have any uniforms - it's important to still set them
        self.gfx.apply_uniforms(&rpass, &MyUniforms);
        
        // Finally, draw
        self.gfx.draw(&rpass, 0, 3, None);

        // Consume and end our render pass
        self.gfx.end_render_pass(rpass);

        // Present to the screen
        self.gfx.present();

        // Even though we don't have any objects in this specific example - I'm using this as an example of how the API is supposed to be used
        self.gfx.perform_gc();
    }

    fn update(&mut self) {}
}

fn main() {
    mq::start(
        Conf::default(), 
        || Box::new(TriangleApp::new(mq::window::new_rendering_backend()))
    );
}
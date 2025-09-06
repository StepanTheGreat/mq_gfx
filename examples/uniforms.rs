//! This example shows how to use

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use miniquad as mq;

use miniquad::conf::Conf;
use mq_gfx::{
    Bindings, Buffer, BufferInit, DynMeshCPU, GraphicsContext, Pipeline, UVec2, Uniforms, Vertex,
    make_mesh,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Vertex)]
#[step_mode(per_vertex)]
struct MyVertex {
    position: [f32; 2],
}

impl MyVertex {
    /// We will create this constructor to simplify making a triangle using the [make_mesh] macro
    fn new(position: [f32; 2]) -> Self {
        Self { position }
    }
}

#[repr(C)]
#[allow(non_snake_case)]
#[derive(Clone, Copy, Pod, Zeroable, Uniforms)]
struct MyUniforms {
    /// Define a float uniform
    iTime: f32,

    /// Define a `vec2` uniform.
    ///
    /// It's important to use these marker types, as it allows avoiding ambiguity in cases
    /// where `[f32; 2]` can mean either a `vec2`, or an array of 2 floats.
    iResolution: UVec2,
}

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

/// Shader made by kishimisu:
///
/// [Shadertoy](https://www.shadertoy.com/view/mtyGWy)
/// [Youtube](https://youtu.be/f4s1h2YETNY?si=Re2CgceAF-tLuPBE)
const SHADER_FRAG: &'static str = include_str!("./shader_example.glsl");

/// A simple screen-quad mesh constructor
fn screen_mesh() -> DynMeshCPU<MyVertex> {
    make_mesh!(
        // Our vertex type
        MyVertex,
        // Our verticies
        [
            ([-1.0, 1.0]),  // top-left
            ([1.0, 1.0]),   // top-right
            ([-1.0, -1.0]), // bottom-left
            ([1.0, -1.0]),  // bottom-right
        ],
        // Our indices
        [0, 1, 2, 1, 3, 2]
    )
}

/// Our basic uniforms app
struct UniformsApp {
    gfx: GraphicsContext,
    pipeline: Pipeline<MyVertex, MyUniforms>,

    buffer_vert: Buffer<MyVertex>,
    buffer_ind: Buffer<u32>,

    instant: Instant,
    time: f32,
}

impl UniformsApp {
    fn new(backend: Box<dyn mq::RenderingBackend>) -> Self {
        let gfx = GraphicsContext::new(backend);

        // Create our shader. Don't worry, the pipeline will keep it alive
        let shader = gfx.make_shader_glsl(SHADER_VERT, SHADER_FRAG).unwrap();

        // Create our pipeline using our shader and default pipeline parameters
        let pipeline = gfx.make_pipeline(&shader, mq::PipelineParams::default());

        // Create our mesh.
        let mesh = screen_mesh();

        // Create and initialize an immutable vertex buffer with the vertices of our mesh
        let buffer_vert = gfx.make_buffer(
            mq::BufferUsage::Immutable,
            BufferInit::WithData(mesh.get_vertices()),
        );

        // Same thing, but for the indices of our mesh
        let buffer_ind = gfx.make_buffer(
            mq::BufferUsage::Immutable,
            BufferInit::WithData(mesh.get_indices()),
        );

        Self {
            gfx,
            pipeline,

            buffer_vert,
            buffer_ind,

            instant: Instant::now(),
            time: 0.0,
        }
    }
}

impl mq::EventHandler for UniformsApp {
    fn draw(&mut self) {
        self.time = self.instant.elapsed().as_secs_f32();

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

        let (w, h) = mq::window::screen_size();
        // Even though we don't have any uniforms - it's important to still set them
        self.gfx.apply_uniforms(
            &rpass,
            &MyUniforms {
                iTime: self.time,
                iResolution: [w, h],
            },
        );

        // Finally, draw (this time 6 vertices)
        self.gfx.draw(&rpass, 0, 6, None);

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
    mq::start(Conf::default(), || {
        Box::new(UniformsApp::new(mq::window::new_rendering_backend()))
    });
}

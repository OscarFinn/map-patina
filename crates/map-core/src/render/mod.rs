//! Checkerboard render pipeline: wgpu device/surface setup and per-frame draw.
//!
//! Content is anchor-relative: the checkerboard's vertices are mesh-local (offsets
//! from its anchor, see `mesh`), and each frame `Engine::render` combines the camera's
//! f64 world->clip matrix with an f64 anchor translation before casting the result to
//! f32 for upload — the mesh's own vertex data never carries raw world coordinates.

mod mesh;

use glam::{DMat4, DVec2, dvec3};
use wgpu::VertexFormat::{Float32x2, Float32x3};
use wgpu::util::DeviceExt;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, Buffer, ColorTargetState, CurrentSurfaceTexture as Cst, Device,
    DeviceDescriptor, FragmentState, Instance, PipelineLayoutDescriptor, PowerPreference, Queue,
    RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor,
    ShaderSource, Surface, SurfaceConfiguration, SurfaceTarget, VertexState,
};

use crate::camera::Camera;

/// Colour behind the checkerboard: what shows through the void beyond its finite
/// extent.
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.15,
    g: 0.15,
    b: 0.17,
    a: 1.0,
};

/// Owns the GPU device/surface/pipeline and draws the checkerboard each frame.
pub struct Engine {
    surface: Surface<'static>,
    device: Device,
    queue: Queue,
    config: SurfaceConfiguration,
    pipeline: RenderPipeline,
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
    transform_buffer: Buffer,
    transform_bind_group: BindGroup,
    anchor: DVec2,
}

impl Engine {
    /// Creates the GPU device/surface for `target` at `width`x`height` physical px and
    /// uploads the checkerboard mesh. `target` is anything implementing
    /// `raw-window-handle`'s window/display traits (e.g. a `winit` window).
    pub async fn new(target: impl Into<SurfaceTarget<'static>>, width: u32, height: u32) -> Self {
        let instance = Instance::default();
        let surface = instance.create_surface(target).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .unwrap();

        // shader.wgsl passes a single vec3 between stages: the iOS Simulator's Metal
        // device offers 15 inter-stage variables where wgpu's default request (16)
        // gets refused outright, so ask for only what's used.
        let required_limits = wgpu::Limits {
            max_inter_stage_shader_variables: 4,
            ..Default::default()
        };
        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: None,
                required_limits,
                ..Default::default()
            })
            .await
            .unwrap();

        let mut config = surface.get_default_config(&adapter, width, height).unwrap();
        // iOS rendered at 60Hz with 1, 120Hz with 2.
        config.desired_maximum_frame_latency = 2;
        surface.configure(&device, &config);

        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("shader.wgsl"))),
        });

        let checkerboard = mesh::generate();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Checkerboard Vertex Buffer"),
            contents: bytemuck::cast_slice(&checkerboard.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Checkerboard Index Buffer"),
            contents: bytemuck::cast_slice(&checkerboard.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let index_count = checkerboard.indices.len() as u32;

        let transform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Transform Buffer"),
            contents: bytemuck::bytes_of(&glam::Mat4::IDENTITY),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let transform_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Transform Bind Group Layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let transform_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Transform Bind Group"),
            layout: &transform_bgl,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: transform_buffer.as_entire_binding(),
            }],
        });

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Checkerboard Pipeline"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Checkerboard Pipeline Layout"),
                bind_group_layouts: &[Some(&transform_bgl)],
                immediate_size: 0,
            })),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<mesh::Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: Float32x3,
                            offset: std::mem::offset_of!(mesh::Vertex, color) as u64,
                            shader_location: 1,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            multisample: wgpu::MultisampleState::default(),
            depth_stencil: None,
            cache: None,
            multiview_mask: None,
        });

        Engine {
            surface,
            device,
            queue,
            config,
            pipeline,
            vertex_buffer,
            index_buffer,
            index_count,
            transform_buffer,
            transform_bind_group,
            anchor: mesh::anchor_world(),
        }
    }

    /// World position (normalized Web Mercator) the checkerboard mesh is anchored at.
    pub fn anchor(&self) -> DVec2 {
        self.anchor
    }

    /// Reconfigures the surface for a new physical-px size. A zero dimension (e.g. a
    /// minimized window) is ignored rather than passed to `configure`.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    /// Draws one frame with `camera`'s current pose. Returns `true` if the caller
    /// should request another redraw soon, `false` if nothing further is needed right
    /// now (the surface is occluded).
    pub fn render(&mut self, camera: &Camera) -> bool {
        let anchor_translation = DMat4::from_translation(dvec3(self.anchor.x, self.anchor.y, 0.0));
        let transform = (camera.matrix() * anchor_translation).as_mat4();
        self.queue
            .write_buffer(&self.transform_buffer, 0, bytemuck::bytes_of(&transform));

        match self.surface.get_current_texture() {
            Cst::Success(frame) | Cst::Suboptimal(frame) => {
                let view = frame.texture.create_view(&Default::default());
                let mut encoder = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                        label: Some("Checkerboard Pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        ..Default::default()
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
                    pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.set_bind_group(0, Some(&self.transform_bind_group), &[]);
                    pass.draw_indexed(0..self.index_count, 0, 0..1);
                }
                self.queue.submit([encoder.finish()]);
                self.queue.present(frame);
                true
            }
            Cst::Timeout => true,
            Cst::Occluded => false,
            Cst::Lost | Cst::Outdated => {
                self.surface.configure(&self.device, &self.config);
                true
            }
            Cst::Validation => panic!("Validation error in Surface::get_current_texture"),
        }
    }
}

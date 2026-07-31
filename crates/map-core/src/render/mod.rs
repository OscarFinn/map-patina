//! Tile + checkerboard render pipelines: wgpu device/surface setup and per-frame draw.
//!
//! Content is anchor-relative: every mesh's vertices are mesh-local (the
//! checkerboard's own offsets from its fixed anchor, a tile's offsets from its
//! own north-west corner — see `tiles::mesh`), and each frame `Engine::render`
//! combines the camera's f64 world->clip matrix with an f64 translation to the
//! relevant anchor before casting the result to f32 for upload — no mesh ever
//! carries raw world coordinates.
//!
//! Per-tile transform mechanism: wgpu 30 "immediates" (the push-constant
//! replacement — see `Features::IMMEDIATES`), set fresh via
//! `RenderPass::set_immediates` before each tile's draw call, rather than a
//! bind-group-backed uniform buffer. A single shared uniform buffer rewritten
//! once per tile via `queue.write_buffer` doesn't work here: those writes are
//! queue-timeline operations ordered against `submit()` calls, not against the
//! draw calls recorded into one command buffer, so every write before a single
//! `submit()` would land before *any* of that buffer's draws execute — the
//! buffer would just hold the last-written tile's matrix for every draw.
//! Immediates are recorded directly into the command buffer instead, so they
//! interleave correctly with per-tile draws in one render pass. The
//! alternative (one uniform buffer + bind group per cached tile) would also
//! work but means bookkeeping a bind group per GPU-resident tile (up to
//! `GPU_TILE_CACHE_CAP`) for no benefit over one small immediate block.
//!
//! Fills-then-lines is applied across the whole resident set, not per tile:
//! every resident tile's fill mesh is drawn before any tile's line mesh, so a
//! neighbour's ground fill never paints over this tile's roads at the shared
//! edge. Painter's order throughout, no depth buffer.

mod gpu_tile;
mod mesh;
mod tile_cache;

use glam::{DMat4, DVec2, Mat4, dvec3};
use wgpu::VertexFormat::{Float32x2, Float32x3, Uint32};
use wgpu::util::DeviceExt;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, Buffer, ColorTargetState, CurrentSurfaceTexture as Cst, Device,
    DeviceDescriptor, FragmentState, Instance, PipelineLayoutDescriptor, PowerPreference, Queue,
    RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor,
    ShaderSource, Surface, SurfaceConfiguration, SurfaceTarget, VertexState,
};

use crate::camera::Camera;
use crate::tiles::{self, FillVertex, LineVertex, TileId, TileSource, width_px};
use gpu_tile::GpuTile;
use tile_cache::TileCache;

/// Colour behind everything: what shows through the void beyond loaded tiles /
/// the checkerboard's finite extent.
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.15,
    g: 0.15,
    b: 0.17,
    a: 1.0,
};

/// Bytes of immediate data the fill/line pipelines carry: one f32 4x4 matrix
/// (the per-tile placement transform, see the module doc). Comfortably under
/// every backend's guaranteed minimum (Vulkan/DX12: >=128B, Metal: 4096B).
const TILE_TRANSFORM_IMMEDIATE_BYTES: u32 = 64;

/// Concurrent in-flight tile requests allowed at once (see `TileCache`'s
/// in-flight bookkeeping). Requests are reissued fresh from the current
/// nearest-first missing list every frame — no persistent queue — so this cap
/// is what actually bounds concurrent worker load, not a per-frame issuance
/// count: with fewer than this many outstanding, `render` tops back up to it.
const IN_FLIGHT_CAP: usize = 6;

/// GPU-resident tile cap: at least the resident-set hard cap, so a full
/// resident set is never partially evicted, with headroom so a tile that
/// scrolls just off-screen isn't immediately re-fetched if it scrolls back.
const GPU_TILE_CACHE_CAP: usize = 128;

/// One uniform slot per `tiles::LineClass` variant (currently 11, including
/// `Waterway`) — must track that enum's variant count; `LINE_DRAW_ORDER` lists
/// every variant exactly once, so its length is the authoritative source.
const WIDTH_CLASS_COUNT: usize = tiles::LINE_DRAW_ORDER.len();

/// Owns the GPU device/surface/pipelines and draws the current resident tile
/// set (plus, optionally, the checkerboard debug overlay) each frame.
pub struct Engine {
    surface: Surface<'static>,
    device: Device,
    queue: Queue,
    config: SurfaceConfiguration,

    checkerboard_pipeline: RenderPipeline,
    checkerboard_vertex_buffer: Buffer,
    checkerboard_index_buffer: Buffer,
    checkerboard_index_count: u32,
    checkerboard_transform_buffer: Buffer,
    checkerboard_transform_bind_group: BindGroup,
    /// Debug overlay, off by default. Toggled via `toggle_checkerboard`; key
    /// binding is whoever owns input handling's concern, not the engine's.
    checkerboard_enabled: bool,
    anchor: DVec2,

    fill_pipeline: RenderPipeline,
    line_pipeline: RenderPipeline,
    /// Per-`LineClass` half-width, tile-local units, re-evaluated from
    /// `tiles::width_px` at the camera's zoom and rewritten once per frame —
    /// shared by every tile's line draws this frame (unlike the per-tile
    /// transform, this value doesn't vary per tile, so a plain per-frame
    /// uniform write is correct: see the module doc on why immediates are used
    /// for the value that *does* vary per draw).
    line_widths_buffer: Buffer,
    line_widths_bind_group: BindGroup,

    /// `None` until a caller supplies one (e.g. the desktop harness's
    /// `DiskTileSource`) — with no source, resident tiles are simply never
    /// loaded, and the engine draws void (plus the checkerboard, if enabled).
    tile_source: Option<Box<dyn TileSource>>,
    tile_cache: TileCache<GpuTile>,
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

        // Every shader here passes a single vec3 (flat colour) between vertex and
        // fragment stages: the iOS Simulator's Metal device offers 15 inter-stage
        // variables where wgpu's default request (16) gets refused outright, so
        // ask for only what's used, with headroom for future locations.
        let required_limits = wgpu::Limits {
            max_inter_stage_shader_variables: 4,
            max_immediate_size: TILE_TRANSFORM_IMMEDIATE_BYTES,
            ..Default::default()
        };
        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::IMMEDIATES,
                required_limits,
                ..Default::default()
            })
            .await
            .unwrap();

        let mut config = surface.get_default_config(&adapter, width, height).unwrap();
        // iOS rendered at 60Hz with 1, 120Hz with 2.
        config.desired_maximum_frame_latency = 2;
        surface.configure(&device, &config);

        let checkerboard_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Checkerboard Shader"),
            source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("shader.wgsl"))),
        });

        let checkerboard = mesh::generate();
        let checkerboard_vertex_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Checkerboard Vertex Buffer"),
                contents: bytemuck::cast_slice(&checkerboard.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let checkerboard_index_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Checkerboard Index Buffer"),
                contents: bytemuck::cast_slice(&checkerboard.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
        let checkerboard_index_count = checkerboard.indices.len() as u32;

        let checkerboard_transform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Checkerboard Transform Buffer"),
                contents: bytemuck::bytes_of(&Mat4::IDENTITY),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let checkerboard_transform_bgl =
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("Checkerboard Transform Bind Group Layout"),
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

        let checkerboard_transform_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Checkerboard Transform Bind Group"),
            layout: &checkerboard_transform_bgl,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: checkerboard_transform_buffer.as_entire_binding(),
            }],
        });

        let checkerboard_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Checkerboard Pipeline"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Checkerboard Pipeline Layout"),
                bind_group_layouts: &[Some(&checkerboard_transform_bgl)],
                immediate_size: 0,
            })),
            vertex: VertexState {
                module: &checkerboard_shader,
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
                module: &checkerboard_shader,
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

        let fill_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Tile Fill Shader"),
            source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("tile_fill.wgsl"))),
        });
        let fill_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Tile Fill Pipeline"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Tile Fill Pipeline Layout"),
                bind_group_layouts: &[],
                immediate_size: TILE_TRANSFORM_IMMEDIATE_BYTES,
            })),
            vertex: VertexState {
                module: &fill_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<FillVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: Float32x3,
                            offset: std::mem::offset_of!(FillVertex, color) as u64,
                            shader_location: 1,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &fill_shader,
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

        let line_widths_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Line Widths Buffer"),
            contents: bytemuck::bytes_of(&[[0.0f32; 4]; WIDTH_CLASS_COUNT]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let line_widths_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Line Widths Bind Group Layout"),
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
        let line_widths_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Line Widths Bind Group"),
            layout: &line_widths_bgl,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: line_widths_buffer.as_entire_binding(),
            }],
        });

        let line_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Tile Line Shader"),
            source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("tile_line.wgsl"))),
        });
        let line_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Tile Line Pipeline"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Tile Line Pipeline Layout"),
                bind_group_layouts: &[Some(&line_widths_bgl)],
                immediate_size: TILE_TRANSFORM_IMMEDIATE_BYTES,
            })),
            vertex: VertexState {
                module: &line_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<LineVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: Float32x2,
                            offset: std::mem::offset_of!(LineVertex, normal) as u64,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: Float32x3,
                            offset: std::mem::offset_of!(LineVertex, color) as u64,
                            shader_location: 2,
                        },
                        wgpu::VertexAttribute {
                            format: Uint32,
                            offset: std::mem::offset_of!(LineVertex, width_class) as u64,
                            shader_location: 3,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &line_shader,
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

            checkerboard_pipeline,
            checkerboard_vertex_buffer,
            checkerboard_index_buffer,
            checkerboard_index_count,
            checkerboard_transform_buffer,
            checkerboard_transform_bind_group,
            checkerboard_enabled: false,
            anchor: mesh::anchor_world(),

            fill_pipeline,
            line_pipeline,
            line_widths_buffer,
            line_widths_bind_group,

            tile_source: None,
            tile_cache: TileCache::new(),
        }
    }

    /// World position (normalized Web Mercator) the checkerboard mesh is anchored at.
    pub fn anchor(&self) -> DVec2 {
        self.anchor
    }

    /// Supplies the tile source `render` loads resident tiles through. With no
    /// source set, the engine draws void (plus the checkerboard, if enabled) —
    /// see the `tile_source` field's doc.
    pub fn set_tile_source(&mut self, source: Box<dyn TileSource>) {
        self.tile_source = Some(source);
    }

    /// Flips the checkerboard debug overlay on/off (default off). Key binding is
    /// whoever owns input handling's concern; this just flips the flag and logs
    /// the new state.
    pub fn toggle_checkerboard(&mut self) {
        self.checkerboard_enabled = !self.checkerboard_enabled;
        log::info!(
            "checkerboard debug overlay: {}",
            if self.checkerboard_enabled {
                "on"
            } else {
                "off"
            }
        );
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
        let resident = tiles::resident_set(camera);
        self.tile_cache.begin_frame(&resident);

        if let Some(source) = &self.tile_source {
            // Drain first: freeing up in-flight slots before issuing this
            // frame's new requests is what lets `missing` immediately refill
            // them, rather than waiting a frame behind every delivery.
            for (id, mesh) in source.drain_completed() {
                match mesh {
                    Some(tile_mesh) => {
                        let gpu_tile = GpuTile::upload(&self.device, &tile_mesh);
                        self.tile_cache.insert(id, gpu_tile);
                    }
                    // Tombstoning is what stops this tile re-entering `missing`
                    // (and therefore being re-requested) every subsequent
                    // frame it's still nearest-first — see `tiles::load`'s doc
                    // for the failure warn itself, now logged on the worker
                    // thread that hit it rather than here.
                    None => self.tile_cache.mark_absent(id),
                }
            }

            // Unbounded GPU upload above: decode/tessellate already happened
            // off-thread, so all a delivery costs the render thread is one
            // buffer upload — trivial even if every in-flight slot lands the
            // same frame.
            for id in self.tile_cache.missing(&resident, IN_FLIGHT_CAP) {
                source.request(id);
                self.tile_cache.mark_in_flight(id);
            }
        }
        // Evicted `GpuTile`s drop here, freeing their GPU buffers.
        self.tile_cache
            .evict_above_cap(GPU_TILE_CACHE_CAP, &resident);

        let checkerboard_transform = (camera.matrix()
            * DMat4::from_translation(dvec3(self.anchor.x, self.anchor.y, 0.0)))
        .as_mat4();
        self.queue.write_buffer(
            &self.checkerboard_transform_buffer,
            0,
            bytemuck::bytes_of(&checkerboard_transform),
        );

        let zoom = camera.pose().zoom;
        let mut widths = [[0.0f32; 4]; WIDTH_CLASS_COUNT];
        for &class in tiles::LINE_DRAW_ORDER {
            // Tile-local coordinates already are normalized-mercator world units
            // (baked in at tessellation time — see `tiles::tessellate`'s doc), so
            // px -> tile-local is exactly the camera's px-per-world-unit scale;
            // no further per-tile conversion is needed at draw time.
            let half_width_local = (width_px(class, zoom) as f64 * 0.5 / camera.scale()) as f32;
            widths[class.width_class_index() as usize][0] = half_width_local;
        }
        self.queue
            .write_buffer(&self.line_widths_buffer, 0, bytemuck::bytes_of(&widths));

        match self.surface.get_current_texture() {
            Cst::Success(frame) | Cst::Suboptimal(frame) => {
                let view = frame.texture.create_view(&Default::default());
                let mut encoder = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                        label: Some("Tile Pass"),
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

                    if self.checkerboard_enabled {
                        pass.set_pipeline(&self.checkerboard_pipeline);
                        pass.set_vertex_buffer(0, self.checkerboard_vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            self.checkerboard_index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.set_bind_group(0, Some(&self.checkerboard_transform_bind_group), &[]);
                        pass.draw_indexed(0..self.checkerboard_index_count, 0, 0..1);
                    }

                    // All resident fills before any resident line — see the module
                    // doc on why this is done across tiles, not per tile.
                    pass.set_pipeline(&self.fill_pipeline);
                    for &id in &resident {
                        let Some(gpu_tile) = self.tile_cache.get(id) else {
                            continue; // Not yet loaded this frame.
                        };
                        let Some(fill) = &gpu_tile.fill else {
                            continue;
                        };
                        let transform = tile_transform(camera, id);
                        pass.set_immediates(0, bytemuck::bytes_of(&transform));
                        pass.set_vertex_buffer(0, fill.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            fill.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..fill.index_count, 0, 0..1);
                    }

                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_bind_group(0, Some(&self.line_widths_bind_group), &[]);
                    for &id in &resident {
                        let Some(gpu_tile) = self.tile_cache.get(id) else {
                            continue;
                        };
                        let Some(line) = &gpu_tile.line else {
                            continue; // e.g. a tile with no roads/waterways.
                        };
                        let transform = tile_transform(camera, id);
                        pass.set_immediates(0, bytemuck::bytes_of(&transform));
                        pass.set_vertex_buffer(0, line.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            line.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..line.index_count, 0, 0..1);
                    }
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

/// Per-tile placement transform: the camera's world->clip matrix combined with
/// an f64 translation to `id`'s north-west corner, cast to f32 only at the end —
/// the checkerboard's own anchor-relative pattern (see the module doc),
/// evaluated fresh per tile instead of once.
fn tile_transform(camera: &Camera, id: TileId) -> Mat4 {
    let origin = id.rect().min;
    let translation = DMat4::from_translation(dvec3(origin.x, origin.y, 0.0));
    (camera.matrix() * translation).as_mat4()
}

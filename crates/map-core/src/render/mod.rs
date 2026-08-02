//! Tile + checkerboard + LOD-band-overlay render pipelines: wgpu device/surface
//! setup and per-frame draw.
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
//! Fills-then-lines is applied across the whole drawn set, not per tile:
//! every drawn tile's fill mesh is drawn before any tile's line mesh, so a
//! neighbour's ground fill never paints over this tile's roads at the shared
//! edge. Painter's order throughout, no depth buffer.
//!
//! Drawn = resident-and-cached tiles, widened with the nearest cached
//! ancestor of any resident tile that isn't cached yet (`widen_drawn_set`):
//! a still-loading tile's region then falls back to its deepest cached
//! ancestor's content via the ownership machinery below, instead of a hole.

mod gpu_tile;
mod mesh;
mod tile_cache;

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use glam::{DMat4, DVec2, Mat4, dvec3};
use wgpu::VertexFormat::{Float32x2, Float32x3, Uint32};
use wgpu::util::DeviceExt;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, Buffer, ColorTargetState, CompareFunction, CurrentSurfaceTexture as Cst,
    DepthStencilState, Device, DeviceDescriptor, Extent3d, FragmentState, Instance,
    PipelineLayoutDescriptor, PowerPreference, Queue, RenderPassDepthStencilAttachment,
    RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor,
    ShaderSource, StencilFaceState, StencilOperation, StencilState, Surface, SurfaceConfiguration,
    SurfaceTarget, SurfaceTargetUnsafe, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureView, VertexState,
};

use crate::camera::{Camera, world_y_to_lat};
use crate::tiles::{self, FillVertex, LineVertex, LoadOutcome, TileId, TileSource, width_px};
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

/// Bytes of immediate data the band-overlay pipeline carries: the same 4x4
/// placement matrix as the tile pipelines, plus this draw's tint (`vec4f`).
/// Still comfortably under every backend's guaranteed minimum.
const BAND_OVERLAY_IMMEDIATE_BYTES: u32 = 80;

/// Concurrent outstanding tile requests allowed. Issued fresh from the
/// nearest-first missing list every frame (no persistent queue), so this
/// bounds concurrent worker load, not per-frame issuance.
const IN_FLIGHT_CAP: usize = 6;

/// GPU-resident tile cap: at least the resident-set hard cap, so a full
/// resident set is never partially evicted, with headroom so a tile that
/// scrolls just off-screen isn't immediately re-fetched if it scrolls back.
const GPU_TILE_CACHE_CAP: usize = 128;

/// Tile-ownership stencil attachment's format: 8-bit stencil, no depth. Every
/// pipeline drawn in the tile pass carries a `depth_stencil` state against
/// this same format — wgpu requires attachment-compatible pipelines within one
/// render pass (same depth/stencil format, color formats, sample count).
const STENCIL_FORMAT: TextureFormat = TextureFormat::Stencil8;

/// Depth/stencil state for pipelines that never consult tile ownership
/// (checkerboard, band overlay): always draws, never writes the stencil.
fn stencil_ignorant() -> DepthStencilState {
    DepthStencilState::stencil(STENCIL_FORMAT, StencilState::default())
}

/// Depth/stencil state for tile content (fill/line): draws only where the
/// stencil already holds this draw's tile ref, set via `set_stencil_reference`
/// before each tile's draws (see the module doc's fills-then-lines ordering).
/// Never writes — ownership is decided entirely by the mask pre-pass.
fn stencil_owned_only() -> DepthStencilState {
    let face = StencilFaceState {
        compare: CompareFunction::Equal,
        fail_op: StencilOperation::Keep,
        depth_fail_op: StencilOperation::Keep,
        pass_op: StencilOperation::Keep,
    };
    DepthStencilState::stencil(
        STENCIL_FORMAT,
        StencilState {
            front: face,
            back: face,
            read_mask: 0xFF,
            write_mask: 0,
        },
    )
}

/// Depth/stencil state for the mask pre-pass: always draws, replacing the
/// stencil with this draw's tile ref. Mask draws run coarse-to-fine (see
/// `owned_children`'s caller), so a later, finer write always wins where
/// quads from different tiles overlap.
fn stencil_mask_write() -> DepthStencilState {
    let face = StencilFaceState {
        compare: CompareFunction::Always,
        fail_op: StencilOperation::Keep,
        depth_fail_op: StencilOperation::Keep,
        pass_op: StencilOperation::Replace,
    };
    DepthStencilState::stencil(
        STENCIL_FORMAT,
        StencilState {
            front: face,
            back: face,
            read_mask: 0,
            write_mask: 0xFF,
        },
    )
}

/// Creates the tile-ownership stencil attachment at `width`x`height` physical
/// px, cleared implicitly by the render pass's `LoadOp::Clear` each frame —
/// this just (re)allocates the texture, e.g. on init and on resize.
fn create_stencil_view(device: &Device, width: u32, height: u32) -> TextureView {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("Tile Ownership Stencil"),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: STENCIL_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    texture.create_view(&Default::default())
}

/// One uniform slot per `tiles::LineClass` variant (currently 11, including
/// `Waterway`) — must track that enum's variant count; `LINE_DRAW_ORDER` lists
/// every variant exactly once, so its length is the authoritative source.
const WIDTH_CLASS_COUNT: usize = tiles::LINE_DRAW_ORDER.len();

/// Unit-quad vertex: mesh-local position only. Shared by the band overlay
/// (colour rides its immediate block, see `BandOverlayImmediate`) and the
/// stencil mask pre-pass (no colour at all) — both place it via
/// `band_overlay_transform`, so one buffer pair serves both.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct UnitQuadVertex {
    pos: [f32; 2],
}

/// Unit square: each draw scales+places it onto one tile's world rect via
/// `band_overlay_transform`.
const UNIT_QUAD_VERTICES: [UnitQuadVertex; 4] = [
    UnitQuadVertex { pos: [0.0, 0.0] },
    UnitQuadVertex { pos: [1.0, 0.0] },
    UnitQuadVertex { pos: [1.0, 1.0] },
    UnitQuadVertex { pos: [0.0, 1.0] },
];
const UNIT_QUAD_INDICES: [u32; 6] = [0, 1, 2, 0, 2, 3];

/// Immediate data the band-overlay pipeline sets fresh per tile: placement
/// transform plus this draw's tint. Layout must match `band_overlay.wgsl`'s
/// `BandOverlay` struct exactly (`mat4x4f` then `vec4f`, no padding needed —
/// 64 bytes is already 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BandOverlayImmediate {
    transform: Mat4,
    color: [f32; 4],
}

/// Alpha shared by every LOD band tint, so bands read as one system
/// distinguished only by hue.
const BAND_OVERLAY_ALPHA: f32 = 0.35;
/// Tint for z14 tiles (one level coarser than base).
const BAND_TINT_Z14: [f32; 3] = [1.0, 0.85, 0.0];
/// Tint for z13 tiles.
const BAND_TINT_Z13: [f32; 3] = [1.0, 0.45, 0.0];
/// Tint for z12 tiles.
const BAND_TINT_Z12: [f32; 3] = [0.9, 0.05, 0.05];
/// Tint shared by every tile coarser than z12.
const BAND_TINT_COARSER: [f32; 3] = [0.6, 0.0, 0.8];

/// Translucent tint for a resident tile at zoom `z`, or `None` at the base
/// level (`tiles::TILE_Z`), which stays unobscured.
fn band_tint(z: u32) -> Option<[f32; 4]> {
    let rgb = match z {
        tiles::TILE_Z => return None,
        14 => BAND_TINT_Z14,
        13 => BAND_TINT_Z13,
        12 => BAND_TINT_Z12,
        _ if z < 12 => BAND_TINT_COARSER,
        _ => return None, // Defensive: z > TILE_Z never occurs.
    };
    Some([rgb[0], rgb[1], rgb[2], BAND_OVERLAY_ALPHA])
}

/// LOD readout throttle: at most one `log::info!` line per this interval
/// while the band overlay is enabled.
const BAND_LOG_INTERVAL: Duration = Duration::from_secs(1);
/// Web Mercator equatorial circumference, metres: converts a world-unit depth
/// to ground metres as `EQUATOR_CIRCUMFERENCE_M * cos(latitude)`, evaluated at
/// the camera centre's latitude for the LOD readout.
const EQUATOR_CIRCUMFERENCE_M: f64 = 40_075_016.686;

/// Owns the GPU device/surface/pipelines and draws the current resident tile
/// set (plus, optionally, the checkerboard debug overlay) each frame.
pub struct Engine {
    surface: Surface<'static>,
    device: Device,
    queue: Queue,
    config: SurfaceConfiguration,

    /// Tile-ownership stencil attachment, screen-sized; recreated in `resize`.
    stencil_view: TextureView,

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

    /// Unit-quad buffers shared by the band overlay and the stencil mask
    /// pre-pass (see `UnitQuadVertex`).
    unit_quad_vertex_buffer: Buffer,
    unit_quad_index_buffer: Buffer,

    mask_pipeline: RenderPipeline,

    band_overlay_pipeline: RenderPipeline,
    /// LOD-band debug overlay, off by default.
    band_overlay_enabled: bool,
    /// Throttles the LOD readout log line to once per `BAND_LOG_INTERVAL`; `None`
    /// until the overlay has logged at least once.
    last_band_log: Option<Instant>,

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
        Self::from_instance_and_surface(instance, surface, width, height).await
    }

    /// Builds an `Engine` from a raw platform window handle (e.g. an Android
    /// `ANativeWindow`) rather than a safe `raw-window-handle` wrapper.
    ///
    /// # Safety
    /// Same contract as `Instance::create_surface_unsafe`: the handles
    /// carried by `target` must be valid and must remain valid until the
    /// returned `Engine` is dropped.
    pub async unsafe fn new_from_raw(target: SurfaceTargetUnsafe, width: u32, height: u32) -> Self {
        let instance = Instance::default();
        let surface = unsafe { instance.create_surface_unsafe(target) }.unwrap();
        Self::from_instance_and_surface(instance, surface, width, height).await
    }

    /// Shared construction tail of `new`/`new_from_raw`: adapter, device,
    /// pipelines, and buffers for an already-created surface.
    async fn from_instance_and_surface(
        instance: Instance,
        surface: Surface<'static>,
        width: u32,
        height: u32,
    ) -> Self {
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
            max_immediate_size: BAND_OVERLAY_IMMEDIATE_BYTES,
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

        let stencil_view = create_stencil_view(&device, config.width, config.height);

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
            depth_stencil: Some(stencil_ignorant()),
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
            depth_stencil: Some(stencil_owned_only()),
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
            depth_stencil: Some(stencil_owned_only()),
            cache: None,
            multiview_mask: None,
        });

        let unit_quad_vertex_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Unit Quad Vertex Buffer"),
                contents: bytemuck::cast_slice(&UNIT_QUAD_VERTICES),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let unit_quad_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Unit Quad Index Buffer"),
            contents: bytemuck::cast_slice(&UNIT_QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });

        let mask_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Tile Ownership Mask Shader"),
            source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("tile_mask.wgsl"))),
        });
        let mask_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Tile Ownership Mask Pipeline"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Tile Ownership Mask Pipeline Layout"),
                bind_group_layouts: &[],
                immediate_size: TILE_TRANSFORM_IMMEDIATE_BYTES,
            })),
            vertex: VertexState {
                module: &mask_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<UnitQuadVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: Float32x2,
                        offset: 0,
                        shader_location: 0,
                    }],
                })],
                compilation_options: Default::default(),
            },
            // A fragment stage with all colour writes off: the pass has a
            // colour attachment, and pipeline/pass attachment lists must
            // match even for stencil-only draws.
            fragment: Some(FragmentState {
                module: &mask_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format: config.format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            multisample: wgpu::MultisampleState::default(),
            depth_stencil: Some(stencil_mask_write()),
            cache: None,
            multiview_mask: None,
        });

        let band_overlay_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Band Overlay Shader"),
            source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "band_overlay.wgsl"
            ))),
        });
        let band_overlay_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Band Overlay Pipeline"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Band Overlay Pipeline Layout"),
                bind_group_layouts: &[],
                immediate_size: BAND_OVERLAY_IMMEDIATE_BYTES,
            })),
            vertex: VertexState {
                module: &band_overlay_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<UnitQuadVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: Float32x2,
                        offset: 0,
                        shader_location: 0,
                    }],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &band_overlay_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            multisample: wgpu::MultisampleState::default(),
            depth_stencil: Some(stencil_ignorant()),
            cache: None,
            multiview_mask: None,
        });

        Engine {
            surface,
            device,
            queue,
            config,

            stencil_view,

            checkerboard_pipeline,
            checkerboard_vertex_buffer,
            checkerboard_index_buffer,
            checkerboard_index_count,
            checkerboard_transform_buffer,
            checkerboard_transform_bind_group,
            checkerboard_enabled: false,
            anchor: mesh::anchor_world(),

            unit_quad_vertex_buffer,
            unit_quad_index_buffer,

            mask_pipeline,

            band_overlay_pipeline,
            band_overlay_enabled: false,
            last_band_log: None,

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

    /// Flips the LOD band debug overlay on/off (default off): a translucent
    /// tint per resident tile coarser than the base zoom, plus a throttled
    /// `log::info!` readout while enabled.
    pub fn toggle_band_overlay(&mut self) {
        self.band_overlay_enabled = !self.band_overlay_enabled;
        log::info!(
            "LOD band debug overlay: {}",
            if self.band_overlay_enabled {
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
        self.stencil_view = create_stencil_view(&self.device, width, height);
    }

    /// Draws one frame with `camera`'s current pose. Returns `true` if the caller
    /// should request another redraw soon, `false` if nothing further is needed right
    /// now (the surface is occluded).
    pub fn render(&mut self, camera: &Camera) -> bool {
        let now = Instant::now();
        let resident = tiles::resident_set(camera);
        self.tile_cache.begin_frame(&resident);

        if let Some(source) = &self.tile_source {
            // Drain before issuing, so freed in-flight slots refill this
            // same frame.
            for (id, outcome) in source.drain_completed() {
                match outcome {
                    LoadOutcome::Loaded(tile_mesh) => {
                        let gpu_tile = GpuTile::upload(&self.device, &tile_mesh);
                        self.tile_cache.insert(id, gpu_tile);
                    }
                    // Tombstone: stops the tile re-entering `missing` while it
                    // stays resident. The failure warn is logged worker-side.
                    LoadOutcome::Absent => self.tile_cache.mark_absent(id),
                    // Backs off: re-enters `missing` once its backoff passes.
                    LoadOutcome::Transient => self.tile_cache.mark_transient(id, now),
                }
            }

            // Uploads above are unbounded per frame: a delivery only costs the
            // render thread one buffer upload. Coarse-first: a fresh region's
            // few coarse roots request before its fine tiles, so it paints
            // coarse coverage instead of a hole while the fine tiles stream in.
            for id in self
                .tile_cache
                .missing(&coarse_first(&resident), IN_FLIGHT_CAP, now)
            {
                source.request(id);
                self.tile_cache.mark_in_flight(id);
            }
        }
        // Evicted `GpuTile`s drop here, freeing their GPU buffers.
        self.tile_cache
            .evict_above_cap(GPU_TILE_CACHE_CAP, &resident);

        // Drawn = resident-and-cached, widened with fallback ancestors: what
        // the mask pre-pass and the fill/line passes draw and compute
        // ownership over (see `owned_children`, `widen_drawn_set`). The band
        // overlay stays scoped to resident tiles only (see its loop below).
        let drawn: HashSet<TileId> =
            widen_drawn_set(&resident, |id| self.tile_cache.get(id).is_some());
        let stencil_refs = assign_stencil_refs(&drawn);
        // Coarse-to-fine, so overlapping mask quads (a coarser ancestor's
        // blanket write over a deeper drawn tile whose direct parent hasn't
        // loaded yet) resolve to the finer, later write.
        let mut mask_order: Vec<TileId> = drawn.iter().copied().collect();
        mask_order.sort_by_key(|id| id.z);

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

        if self.band_overlay_enabled
            && self
                .last_band_log
                .is_none_or(|last| now.duration_since(last) >= BAND_LOG_INTERVAL)
        {
            self.last_band_log = Some(now);
            log::info!("{}", band_log_line(camera, &resident));
        }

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
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: &self.stencil_view,
                            depth_ops: None,
                            stencil_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0),
                                store: wgpu::StoreOp::Store,
                            }),
                        }),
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

                    // Mask pre-pass: claims each drawn tile's owned area in the
                    // stencil buffer before any content reads it (see
                    // `owned_children` and the module doc's ownership model).
                    pass.set_pipeline(&self.mask_pipeline);
                    pass.set_vertex_buffer(0, self.unit_quad_vertex_buffer.slice(..));
                    pass.set_index_buffer(
                        self.unit_quad_index_buffer.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );
                    for &id in &mask_order {
                        let stencil_ref = stencil_refs[&id];
                        pass.set_stencil_reference(stencil_ref as u32);
                        for child in owned_children(&drawn, id) {
                            let transform = band_overlay_transform(camera, child);
                            pass.set_immediates(0, bytemuck::bytes_of(&transform));
                            pass.draw_indexed(0..UNIT_QUAD_INDICES.len() as u32, 0, 0..1);
                        }
                    }

                    // All drawn fills before any drawn line — see the module
                    // doc on why this is done across tiles, not per tile.
                    pass.set_pipeline(&self.fill_pipeline);
                    for &id in &drawn {
                        let Some(gpu_tile) = self.tile_cache.get(id) else {
                            continue; // drawn only ever holds cached ids; defensive.
                        };
                        let Some(fill) = &gpu_tile.fill else {
                            continue;
                        };
                        pass.set_stencil_reference(stencil_refs[&id] as u32);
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
                    for &id in &drawn {
                        let Some(gpu_tile) = self.tile_cache.get(id) else {
                            continue; // drawn only ever holds cached ids; defensive.
                        };
                        let Some(line) = &gpu_tile.line else {
                            continue; // e.g. a tile with no roads/waterways.
                        };
                        pass.set_stencil_reference(stencil_refs[&id] as u32);
                        let transform = tile_transform(camera, id);
                        pass.set_immediates(0, bytemuck::bytes_of(&transform));
                        pass.set_vertex_buffer(0, line.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            line.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..line.index_count, 0, 0..1);
                    }

                    // After fills+lines, so the tint reads against finished tile
                    // content rather than being drawn over by a later tile.
                    if self.band_overlay_enabled {
                        // Ownership per child-quadrant: a tile tints only the
                        // quadrants no drawn child covers, so each region shows
                        // exactly its finest drawn tile's colour.
                        pass.set_pipeline(&self.band_overlay_pipeline);
                        pass.set_vertex_buffer(0, self.unit_quad_vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            self.unit_quad_index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        for &id in &resident {
                            if !drawn.contains(&id) {
                                continue;
                            }
                            let Some(color) = band_tint(id.z) else {
                                continue; // Base level: stays unobscured.
                            };
                            for child in owned_children(&drawn, id) {
                                let immediate = BandOverlayImmediate {
                                    transform: band_overlay_transform(camera, child),
                                    color,
                                };
                                pass.set_immediates(0, bytemuck::bytes_of(&immediate));
                                pass.draw_indexed(0..UNIT_QUAD_INDICES.len() as u32, 0, 0..1);
                            }
                        }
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

/// Placement transform for the band-overlay unit quad covering `id`'s world
/// rect: `tile_transform`'s translation, plus a scale to `id`'s rect size —
/// unlike tile meshes (already tessellated to their own tile-sized span), the
/// shared unit quad needs that span applied at draw time.
fn band_overlay_transform(camera: &Camera, id: TileId) -> Mat4 {
    let rect = id.rect();
    let span = rect.max.x - rect.min.x;
    let placement = DMat4::from_translation(dvec3(rect.min.x, rect.min.y, 0.0))
        * DMat4::from_scale(dvec3(span, span, 1.0));
    (camera.matrix() * placement).as_mat4()
}

/// Child ids of `id` that `id` owns this frame: each child absent from
/// `drawn`. Shared by the mask pre-pass and the band overlay so the two
/// can't diverge — see the module doc's ownership model. At `tiles::TILE_Z`
/// children never appear in `drawn` (the grid stops there), so all four are
/// always owned; no special case needed.
fn owned_children(drawn: &HashSet<TileId>, id: TileId) -> impl Iterator<Item = TileId> + '_ {
    id.children()
        .into_iter()
        .filter(move |child| !drawn.contains(child))
}

/// Nearest cached ancestor of `id`, walking `parent()` toward the root;
/// `None` if nothing up to z0 is cached. `is_cached` abstracts the actual
/// cache lookup so this stays testable without a GPU device.
fn nearest_cached_ancestor(id: TileId, is_cached: &impl Fn(TileId) -> bool) -> Option<TileId> {
    let mut cur = id.parent();
    while let Some(ancestor) = cur {
        if is_cached(ancestor) {
            return Some(ancestor);
        }
        cur = ancestor.parent();
    }
    None
}

/// This frame's drawn set: every `resident` tile that's cached, plus, for
/// each resident tile not yet cached, its nearest cached ancestor (streaming
/// fallback — see the module doc's ownership model). An ancestor shared by
/// several still-loading tiles collapses to one entry.
fn widen_drawn_set(resident: &[TileId], is_cached: impl Fn(TileId) -> bool) -> HashSet<TileId> {
    let mut drawn: HashSet<TileId> = resident
        .iter()
        .copied()
        .filter(|&id| is_cached(id))
        .collect();
    for &id in resident {
        if !drawn.contains(&id)
            && let Some(ancestor) = nearest_cached_ancestor(id, &is_cached)
        {
            drawn.insert(ancestor);
        }
    }
    drawn
}

/// Reorders `resident` for issuance: coarsest z first, nearest-first within
/// each level. Relies on `resident`'s incoming nearest-first order and a
/// stable sort to preserve that order within each z, so a fresh region's few
/// coarse roots request before its fine tiles.
fn coarse_first(resident: &[TileId]) -> Vec<TileId> {
    let mut ordered = resident.to_vec();
    ordered.sort_by_key(|id| id.z);
    ordered
}

/// Unique per-frame stencil ref (1..=n) for each tile in `drawn`; 0 stays
/// reserved for unowned/background. `n` is `drawn.len()`: each resident tile
/// contributes at most one entry (itself if cached, else its nearest cached
/// ancestor, deduped), so this stays bounded by the resident-set cap
/// regardless of ancestor widening — asserted, not handled.
fn assign_stencil_refs(drawn: &HashSet<TileId>) -> HashMap<TileId, u8> {
    debug_assert!(
        drawn.len() < 255,
        "stencil refs are 8-bit (1..=254 drawn tiles supported); got {}",
        drawn.len()
    );
    drawn
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, (i + 1) as u8))
        .collect()
}

/// One `log::info!` line's worth of LOD readout: per-band resident tile
/// counts, then view depth (world units and metres) and fractional effective
/// zoom at the screen centre and the top-edge midpoint, then the band bias.
/// Metres/world-unit uses the camera centre's latitude, per Web Mercator's
/// local scale there.
fn band_log_line(camera: &Camera, resident: &[TileId]) -> String {
    let mut counts = [0usize; (tiles::TILE_Z + 1) as usize];
    for id in resident {
        counts[id.z as usize] += 1;
    }
    let bands: Vec<String> = counts
        .iter()
        .enumerate()
        .rev()
        .filter(|&(_, &count)| count > 0)
        .map(|(z, count)| format!("z{z}:{count}"))
        .collect();

    let quad = camera.visible_ground_quad();
    let centre = camera.pose().centre;
    let top_mid = (quad[0] + quad[1]) * 0.5; // NW/NE midpoint.

    let lat_deg = world_y_to_lat(centre.y);
    let metres_per_world_unit = EQUATOR_CIRCUMFERENCE_M * lat_deg.to_radians().cos();

    let centre_depth = camera.ground_point_depth(centre);
    let top_depth = camera.ground_point_depth(top_mid);

    format!(
        "LOD bands: {} | centre depth={:.4}wu ({:.1}m) zoom={:.3} | top depth={:.4}wu ({:.1}m) zoom={:.3} | bias={:.2}",
        bands.join(" "),
        centre_depth,
        centre_depth * metres_per_world_unit,
        tiles::effective_zoom(camera, centre_depth),
        top_depth,
        top_depth * metres_per_world_unit,
        tiles::effective_zoom(camera, top_depth),
        tiles::LOD_BIAS,
    )
}

#[cfg(test)]
mod band_tint_tests {
    use super::*;

    #[test]
    fn covers_every_band_below_base_and_skips_the_base_level() {
        for z in 0..tiles::TILE_Z {
            assert!(band_tint(z).is_some(), "z{z} should have a tint");
        }
        assert!(
            band_tint(tiles::TILE_Z).is_none(),
            "base level must draw no quad"
        );
    }
}

#[cfg(test)]
mod ownership_tests {
    use super::*;

    #[test]
    fn a_tile_with_no_drawn_children_owns_all_four() {
        let id = TileId::new(10, 5, 5);
        let drawn = HashSet::new();

        let owned: HashSet<TileId> = owned_children(&drawn, id).collect();

        assert_eq!(owned, id.children().into_iter().collect());
    }

    #[test]
    fn a_tile_with_one_drawn_child_owns_exactly_the_other_three() {
        let id = TileId::new(10, 5, 5);
        let children = id.children();
        let drawn: HashSet<TileId> = [children[0]].into_iter().collect();

        let owned: HashSet<TileId> = owned_children(&drawn, id).collect();

        let expected: HashSet<TileId> = children[1..].iter().copied().collect();
        assert_eq!(owned, expected);
    }

    #[test]
    fn a_tile_with_all_children_drawn_owns_nothing() {
        let id = TileId::new(10, 5, 5);
        let drawn: HashSet<TileId> = id.children().into_iter().collect();

        assert!(owned_children(&drawn, id).next().is_none());
    }

    #[test]
    fn a_tile_z_tile_owns_all_four_since_children_never_draw() {
        let id = TileId::new(tiles::TILE_Z, 100, 100);
        // z16 tiles never appear in a drawn set — the grid stops at TILE_Z —
        // so this is the same "nothing drawn" path leaves always take.
        let drawn = HashSet::new();

        let owned: HashSet<TileId> = owned_children(&drawn, id).collect();

        assert_eq!(owned, id.children().into_iter().collect());
    }

    #[test]
    fn ref_assignment_is_unique_and_in_range_at_the_resident_cap() {
        let drawn: HashSet<TileId> = (0..tiles::RESIDENT_SET_CAP as u32)
            .map(|x| TileId::new(tiles::TILE_Z, x, 0))
            .collect();

        let refs = assign_stencil_refs(&drawn);

        assert_eq!(refs.len(), drawn.len());
        let values: HashSet<u8> = refs.values().copied().collect();
        assert_eq!(values.len(), drawn.len(), "refs must be unique");
        assert!(values.iter().all(|&r| r >= 1), "0 is reserved");
    }
}

#[cfg(test)]
mod fallback_ancestor_tests {
    use super::*;

    #[test]
    fn a_tile_with_no_cached_ancestor_anywhere_stays_undrawn() {
        let loading = TileId::new(12, 4, 4);
        let resident = vec![loading];

        let drawn = widen_drawn_set(&resident, |_| false);

        assert!(
            drawn.is_empty(),
            "no cached tile anywhere means nothing draws, same as before this fallback existed"
        );
    }

    #[test]
    fn a_cached_direct_parent_becomes_the_fallback() {
        let loading = TileId::new(12, 4, 4);
        let parent = loading.parent().unwrap();
        let resident = vec![loading];

        let drawn = widen_drawn_set(&resident, |id| id == parent);

        assert_eq!(drawn, HashSet::from([parent]));
    }

    #[test]
    fn an_uncached_parent_is_skipped_in_favour_of_a_cached_grandparent() {
        let loading = TileId::new(12, 4, 4);
        let parent = loading.parent().unwrap(); // not cached
        let grandparent = parent.parent().unwrap(); // cached

        let drawn = widen_drawn_set(&[loading], |id| id == grandparent);

        assert_eq!(drawn, HashSet::from([grandparent]));
    }

    #[test]
    fn an_ancestor_already_resident_and_cached_is_nothing_new() {
        let parent = TileId::new(10, 2, 2);
        let child = parent.children()[0]; // resident, still loading
        let resident = vec![parent, child];

        let drawn = widen_drawn_set(&resident, |id| id == parent);

        assert_eq!(
            drawn,
            HashSet::from([parent]),
            "one entry covers both the direct hit and the fallback"
        );
    }

    #[test]
    fn a_cached_resident_tile_needs_no_fallback() {
        let loaded = TileId::new(12, 4, 4);

        let drawn = widen_drawn_set(&[loaded], |id| id == loaded);

        assert_eq!(drawn, HashSet::from([loaded]));
    }

    #[test]
    fn coarse_first_orders_by_z_then_preserves_nearest_first_within_a_level() {
        let z8 = TileId::new(8, 1, 1);
        let z10a = TileId::new(10, 0, 0);
        let z10b = TileId::new(10, 5, 5);
        let z12a = TileId::new(12, 0, 0);
        let z12b = TileId::new(12, 3, 3);
        // Nearest-first within mixed z, as `resident_set` would emit.
        let resident = vec![z12a, z10a, z8, z12b, z10b];

        let ordered = coarse_first(&resident);

        assert_eq!(ordered, vec![z8, z10a, z10b, z12a, z12b]);
    }

    #[test]
    fn coarse_first_issuance_requests_every_coarser_tile_before_any_finer_one() {
        let cache: TileCache<u32> = TileCache::new();
        let z8 = TileId::new(8, 1, 1);
        let z10a = TileId::new(10, 0, 0);
        let z10b = TileId::new(10, 5, 5);
        let z12a = TileId::new(12, 0, 0);
        let resident = vec![z12a, z10a, z8, z10b]; // nearest-first, mixed z

        let issued = cache.missing(&coarse_first(&resident), 10, Instant::now());

        assert_eq!(issued, vec![z8, z10a, z10b, z12a]);
    }
}

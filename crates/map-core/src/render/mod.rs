//! Tile + checkerboard + LOD-band-overlay render pipelines: wgpu device/surface
//! setup and per-frame draw.
//!
//! Content is anchor-relative: every mesh's vertices are mesh-local (a
//! tile's own NW corner, the checkerboard's fixed anchor — see
//! `tiles::mesh`). Each frame, `Engine::render` combines the camera's f64
//! world->clip matrix with an f64 translation to that anchor, casting to f32
//! only at the end — no mesh ever carries raw world coordinates.
//!
//! Per-tile transform: wgpu immediates (`Features::IMMEDIATES`, the
//! push-constant replacement) via `RenderPass::set_immediates` before each
//! tile's draw — not a uniform buffer. A buffer rewritten per tile with
//! `queue.write_buffer` can't work: those writes land on the queue timeline
//! before `submit()`, not interleaved with the draw calls in one command
//! buffer, so every tile would draw with the last-written matrix. Immediates
//! are recorded straight into the command buffer, so they interleave
//! correctly. (A bind group per cached tile would also work, but costs
//! bookkeeping up to `GPU_TILE_CACHE_CAP` bind groups for no benefit.)
//!
//! Fills-then-lines applies across the whole drawn set, not per tile: every
//! fill draws before any line, so a neighbour's fill never overpaints this
//! tile's roads at the shared edge. Painter's order throughout, no depth
//! buffer.
//!
//! Drawn = resident-and-cached tiles, widened with each not-yet-cached
//! resident tile's nearest cached ancestor (`widen_drawn_set`) — a
//! still-loading tile's region falls back to that ancestor's content
//! instead of a hole.

mod accuracy_circle;
mod gpu_tile;
mod gpu_timing;
mod hull_debug;
mod hull_fill;
mod hull_outline;
mod hull_path;
mod hull_ramp;
mod hulls;
mod mesh;
mod shape_atlas;
// The CPU-side read (`candidate_distance` and everything under it) is what
// the shape shader mirrors and what the bake's own tests measure against; the
// draw path itself never calls it.
#[allow(dead_code)]
mod shape_bake;
mod shape_cache;
mod shape_pass;
#[cfg(test)]
mod shape_test_shapes;
mod shapes;
mod strength_field;
mod style_rows;
mod tile_cache;

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use glam::{DMat4, DVec2, Mat4, dvec3};
use wgpu::VertexFormat::{Float32x2, Float32x3, Uint32};
use wgpu::util::DeviceExt;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, Buffer, ColorTargetState, CompareFunction,
    CurrentSurfaceTexture as Cst, DepthStencilState, Device, DeviceDescriptor, Extent3d,
    FragmentState, Instance, Origin3d, PipelineLayoutDescriptor, PowerPreference, Queue,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, StencilFaceState,
    StencilOperation, StencilState, Surface, SurfaceConfiguration, SurfaceTarget,
    SurfaceTargetUnsafe, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDimension, VertexState,
};

use crate::camera::{Camera, world_y_to_lat};
use crate::patina;
use crate::tiles::{
    self, FillVertex, LineVertex, LoadOutcome, Paint, TileId, TileSource, width_px,
};
use gpu_tile::GpuTile;
use gpu_timing::{FrameQueries, GpuTiming};
use strength_field::PatinaMesh;
use tile_cache::TileCache;

pub use accuracy_circle::LocationPuck;
pub use gpu_timing::{GpuPassTimings, GpuTimestampSupport};
pub use hull_outline::HullFit;
pub use hull_ramp::{HullCurve, HullHueDirection, HullStyleEntry};
pub use hulls::{Hull, HullAlign};
pub use shape_atlas::AtlasOccupancy;
pub use shape_cache::ShapeCacheStats;
pub use shapes::{Fill, Length, Shape, ShapeGeometry, Stroke, StrokeAlign, StyleStack};
pub use strength_field::PatinaCell;
pub use tile_cache::Activity;

/// Colour behind everything: what shows through the void beyond loaded tiles /
/// the checkerboard's finite extent.
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.15,
    g: 0.15,
    b: 0.17,
    a: 1.0,
};

/// Bytes of immediate data the fill/line/mask/strength/hull pipelines carry:
/// one f32 4x4 matrix (the per-tile placement transform, see the module
/// doc). Comfortably under every backend's guaranteed minimum (Vulkan/DX12:
/// >=128B, Metal: 4096B).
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

/// Patina LUT texture format: one RGBA8 texel per strength column, no
/// precision needs beyond the palette's own 8-bit-per-channel source.
const LUT_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

/// LUT width: one column per strength value.
const LUT_WIDTH: u32 = 256;

/// Hull style ramp texture format: Srgb, so `textureLoad` returns linear
/// RGB — colours cross the FFI boundary sRGB-encoded, decoded here at
/// sample time (the LUT's own convention). Alpha passes through untouched.
const HULL_STYLES_FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;

/// Ramp texture width: one texel per edge-distance (t) step
/// (`hull_ramp::bake_ramp`'s column count).
const HULL_STYLES_WIDTH: u32 = 256;
/// Ramp texture height: one row per `Hull::style` index
/// (`hull_ramp::bake_ramp`'s row count).
const HULL_STYLES_HEIGHT: u32 = 256;

/// Tile-ownership stencil attachment format: 8-bit stencil, no depth. Every
/// pipeline drawn in the tile pass shares this format in its `depth_stencil`
/// state — wgpu requires attachment-compatible pipelines within one render
/// pass (matching depth/stencil format, color formats, sample count).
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

/// One uniform slot per `tiles::Paint` row — line vertices index the width
/// uniform by their paint row (rows 0-10 = `LineClass`), and sizing it to the
/// full palette keeps the debug row's index in bounds too. Fill-row slots stay
/// zero, never read.
const WIDTH_CLASS_COUNT: usize = Paint::COUNT;

/// On-screen width of `Paint::Debug` lines (unclassified features surfaced by
/// `tessellate`'s debug flag), logical px. Fixed: debug geometry has no zoom
/// curve of its own.
const DEBUG_LINE_WIDTH_PX: f32 = 2.0;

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

/// Where a frame's pixels land. `Surface` is the on-screen path (desktop
/// window, Android `ANativeWindow`) via `wgpu::Surface`. `Offscreen` is
/// iOS's external-texture route: frames land in a caller-supplied
/// round-robin pool of externally-owned textures (Swift's
/// IOSurface-backed `CVPixelBuffer`s, imported by `map-ffi`'s `ios.rs`).
enum Target {
    Surface {
        surface: Surface<'static>,
        config: SurfaceConfiguration,
    },
    Offscreen {
        // Kept alongside its view purely so the wgpu resource isn't dropped
        // from under the view (wgpu refcounts, but no reason to rely on that).
        targets: Vec<(wgpu::Texture, TextureView)>,
        // Last index rendered into; wraps round-robin over `targets.len()`
        // each `render_offscreen` call. Meaningless until
        // `set_offscreen_targets` runs.
        current: usize,
    },
}

/// Owns the GPU device/surface/pipelines and draws the current resident tile
/// set (plus, optionally, the checkerboard debug overlay) each frame.
pub struct Engine {
    target: Target,
    device: Device,
    queue: Queue,

    /// Tile-ownership stencil attachment, screen-sized; recreated in `resize`.
    stencil_view: TextureView,

    /// Patina strength field: RGBA8 screen-sized target the strength pass
    /// writes and the tile fill/line shaders sample. Built once in
    /// `build_pipelines`; the view + bind group are recreated together
    /// wherever `stencil_view` is (init, resize, offscreen init) — see
    /// `strength_field::create_strength_target`.
    strength_bgl: wgpu::BindGroupLayout,
    strength_view: TextureView,
    strength_bind_group: BindGroup,
    strength_pipeline: RenderPipeline,
    /// Current cell set's GPU mesh, `None` when empty (`set_patina_cells`).
    patina_mesh: Option<PatinaMesh>,
    /// Shared f64 anchor `patina_mesh`'s vertices are relative to — the
    /// last-set cell set's ring centroid. Meaningless while `patina_mesh` is
    /// `None`.
    patina_anchor: DVec2,

    /// Per-hull fill geometry retained across `set_hulls` pushes, plus the
    /// rolling f64 anchor it's built relative to — see `hull_fill`'s module
    /// doc. The anchor is meaningless (`DVec2::ZERO`) while `hull_fill_set`
    /// is `None`.
    hull_retained: hull_fill::RetainedHulls,
    hull_fill_bgl: wgpu::BindGroupLayout,
    hull_fill_pipeline: RenderPipeline,
    /// Current hull set's piece-fill GPU resources, `None` when empty
    /// (`set_hulls`).
    hull_fill_set: Option<hull_fill::HullFillSet>,
    /// Last `set_hulls` call's hull list, kept for `hulls()`.
    hulls: Vec<Hull>,

    /// The shape path: one shared bake atlas, the retained per-shape build
    /// products keyed on geometry, the style rows keyed on fills, and this
    /// push's draw resources (`None` while nothing is pushed).
    shape_atlas: shape_atlas::ShapeAtlas,
    shape_cache: shape_cache::ShapeCache,
    style_rows: style_rows::StyleRows,
    style_row_texture: style_rows::StyleRowTexture,
    shape_pass_bgl: wgpu::BindGroupLayout,
    shape_pass_pipeline: RenderPipeline,
    shape_pass_set: Option<shape_pass::ShapePassSet>,
    /// Last `set_shapes` call's own arguments, kept so the dev bake-density
    /// dial (`set_bake_texels_across`) can re-run the same push at a new
    /// count without the caller resupplying it.
    last_shapes: Vec<Shape>,
    last_stacks: Vec<StyleStack>,

    hull_debug_pipeline: RenderPipeline,
    /// Current hull set's dev debug-outline geometry (vertex buffer, count)
    /// — rebuilt only in `set_hulls`, not per frame. `None` for an empty
    /// hull set.
    hull_debug_lines: Option<(Buffer, u32)>,
    /// Hull debug-outline overlay toggle, off by default — dev diagnostic
    /// (`set_hull_debug_outlines`), never exposed through FFI.
    hull_debug_enabled: bool,
    /// Hull style table, indexed by `Hull::style` — the CPU-side source
    /// `write_hull_ramp_texture` bakes (`hull_ramp::bake_ramp`) and uploads
    /// to `hull_styles_texture`, which the tile shaders sample. Defaults to
    /// `hulls::DEFAULT_HULL_STYLES`.
    hull_styles: Vec<HullStyleEntry>,
    /// Ramp texture the tile shaders sample: 256(t) x 256(style),
    /// `HULL_STYLES_FORMAT`. Rewritten wholesale by `write_hull_ramp_texture`;
    /// not resize-dependent, unlike the strength target.
    hull_styles_texture: Texture,
    hull_styles_bind_group: BindGroup,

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

    /// Accuracy-circle pass's static unit-circle geometry (see
    /// `accuracy_circle::build_mesh`) -- never rebuilt; only the per-frame
    /// placement immediate varies.
    accuracy_circle_mesh: accuracy_circle::CircleMesh,
    accuracy_circle_fill_pipeline: RenderPipeline,
    accuracy_circle_edge_pipeline: RenderPipeline,
    /// Current location fix -- the puck vertex query (`puck::dot_vertices`/
    /// `cone_vertices`) always reflects this regardless of
    /// `location_visible`; the accuracy-circle pass additionally requires
    /// `location_visible` before it draws (see `encode_pass`). `None` before
    /// the first `set_location` call or after a clear.
    location: Option<LocationPuck>,
    /// Whether the accuracy-circle pass may draw at all, toggled by
    /// `set_location_visible` -- the location-puck dot widget's own
    /// lifecycle switch, set on attach and cleared on detach. Default off:
    /// a fresh engine draws no circle until something asks for one.
    location_visible: bool,

    /// Patina LUT texture: fixed 256 x `Paint::COUNT`, rewritten wholesale by
    /// `rebake_lut` on every palette/theme change. No resize interplay, unlike
    /// the strength target.
    lut_texture: Texture,
    lut_bind_group: BindGroup,
    palette_srgb_target: bool,
    /// Per-row flat colour the LUT bakes from — `set_palette`'s input, kept
    /// CPU-side so a theme change alone can rebake without resupplying
    /// colours.
    palette: [[f32; 3]; Paint::COUNT],
    theme: patina::Theme,

    line_pipeline: RenderPipeline,
    /// Per-`LineClass` half-width, tile-local units — re-evaluated from
    /// `tiles::width_px` at the camera's zoom and rewritten once per frame,
    /// shared by every tile's line draws (doesn't vary per tile, unlike the
    /// per-tile transform, so a plain uniform write is correct here).
    line_widths_buffer: Buffer,
    line_widths_bind_group: BindGroup,

    /// `None` until a caller supplies one (e.g. the desktop harness's
    /// `DiskTileSource`) — with no source, resident tiles are simply never
    /// loaded, and the engine draws void (plus the checkerboard, if enabled).
    tile_source: Option<Box<dyn TileSource>>,
    tile_cache: TileCache<GpuTile>,
    /// Tile-load activity as of the last `prepare_frame`; `Settled` until then.
    content_activity: Activity,
    /// Most recent `render`/`render_offscreen` call's stage breakdown — see
    /// `FrameTimings`. Written unconditionally (a few `Instant::now()` calls
    /// per frame cost nothing next to a render), regardless of whether any
    /// caller ever reads it.
    last_frame_timings: FrameTimings,

    /// What this device can measure on the GPU clock, fixed at creation.
    gpu_timestamp_support: GpuTimestampSupport,
    /// Timestamp query ring, built on first enable and kept. `None` until
    /// then, and always on a device that can't measure.
    gpu_timing: Option<GpuTiming>,
    /// Whether frames record GPU timestamps — flipped by the perf-logging
    /// switch. Off costs one branch.
    gpu_timing_enabled: bool,
    /// GPU timings that came back during the last render call — `None` most
    /// frames. Cleared every call, so never stale.
    last_gpu_pass_timings: Option<GpuPassTimings>,
}

/// Every device-resident pipeline/buffer that doesn't depend on the render
/// target (surface vs offscreen) — built once by `build_pipelines`, shared
/// by every `Engine` constructor so the two paths can't drift apart.
struct Pipelines {
    strength_bgl: wgpu::BindGroupLayout,
    strength_pipeline: RenderPipeline,
    hull_fill_bgl: wgpu::BindGroupLayout,
    hull_fill_pipeline: RenderPipeline,
    hull_debug_pipeline: RenderPipeline,

    shape_atlas: shape_atlas::ShapeAtlas,
    style_row_texture: style_rows::StyleRowTexture,
    shape_pass_bgl: wgpu::BindGroupLayout,
    shape_pass_pipeline: RenderPipeline,

    checkerboard_pipeline: RenderPipeline,
    checkerboard_vertex_buffer: Buffer,
    checkerboard_index_buffer: Buffer,
    checkerboard_index_count: u32,
    checkerboard_transform_buffer: Buffer,
    checkerboard_transform_bind_group: BindGroup,

    unit_quad_vertex_buffer: Buffer,
    unit_quad_index_buffer: Buffer,

    mask_pipeline: RenderPipeline,

    band_overlay_pipeline: RenderPipeline,

    fill_pipeline: RenderPipeline,

    accuracy_circle_mesh: accuracy_circle::CircleMesh,
    accuracy_circle_fill_pipeline: RenderPipeline,
    accuracy_circle_edge_pipeline: RenderPipeline,

    lut_texture: Texture,
    lut_bind_group: BindGroup,
    palette_srgb_target: bool,

    hull_styles_texture: Texture,
    hull_styles_bind_group: BindGroup,

    line_pipeline: RenderPipeline,
    line_widths_buffer: Buffer,
    line_widths_bind_group: BindGroup,
}

/// A created device plus what it can measure, passed around whole so the
/// two can't drift apart.
struct GpuDevice {
    device: Device,
    queue: Queue,
    timestamp_support: GpuTimestampSupport,
}

/// Requests an adapter (compatible with `compatible_surface` when given —
/// required on-screen, `None` for offscreen) and a device with the iOS
/// Simulator inter-stage-variable limit fix applied. Shared by every
/// `Engine` constructor so the fix can't drift between paths.
async fn request_adapter_and_device(
    instance: &Instance,
    compatible_surface: Option<&Surface<'static>>,
) -> (wgpu::Adapter, GpuDevice) {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface,
            ..Default::default()
        })
        .await
        .unwrap();

    // Every shader here passes one flat u32 (the paint row) between vertex
    // and fragment stages: the iOS Simulator's Metal device offers 15
    // inter-stage variables where wgpu's default request (16) gets refused
    // outright, so ask for only what's used, with headroom to spare.
    let required_limits = wgpu::Limits {
        max_inter_stage_shader_variables: 4,
        max_immediate_size: BAND_OVERLAY_IMMEDIATE_BYTES,
        ..Default::default()
    };
    // Timestamp features are requested only where the adapter offers them;
    // a device without them is created exactly as before.
    let timestamp_support =
        GpuTimestampSupport::detect(adapter.get_info().backend.to_str(), adapter.features());
    let (device, queue) = adapter
        .request_device(&DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::IMMEDIATES | timestamp_support.required_features(),
            required_limits,
            ..Default::default()
        })
        .await
        .unwrap();

    (
        adapter,
        GpuDevice {
            device,
            queue,
            timestamp_support,
        },
    )
}

/// Builds every pipeline/buffer shared by the surface and offscreen paths —
/// see `Pipelines`. `color_format` is the colour target's pixel format: the
/// surface's own format for the on-screen path, `Bgra8Unorm` (matching the
/// imported IOSurface textures) for the offscreen path.
fn build_pipelines(device: &Device, color_format: TextureFormat) -> Pipelines {
    let strength_bgl = strength_field::bind_group_layout(device);
    let strength_pipeline = strength_field::build_pipeline(device);
    let hull_fill_bgl = hull_fill::bind_group_layout(device);
    let hull_fill_pipeline = hull_fill::build_pipeline(device, &hull_fill_bgl);
    let hull_debug_pipeline = hull_debug::build_pipeline(device, color_format);

    let shape_atlas = shape_atlas::ShapeAtlas::new(device);
    let style_row_texture = style_rows::StyleRowTexture::new(device);
    let shape_pass_bgl = shape_pass::bind_group_layout(device);
    let shape_pass_pipeline = shape_pass::build_pipeline(device, &shape_pass_bgl, color_format);

    let checkerboard_shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Checkerboard Shader"),
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("shader.wgsl"))),
    });

    let checkerboard = mesh::generate();
    let checkerboard_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Checkerboard Vertex Buffer"),
        contents: bytemuck::cast_slice(&checkerboard.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let checkerboard_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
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

    let checkerboard_transform_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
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
                format: color_format,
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
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(concat!(
            env!("OUT_DIR"),
            "/tile_fill.wgsl"
        )))),
    });
    let palette_srgb_target = color_format.is_srgb();
    let lut_texture = device.create_texture(&TextureDescriptor {
        label: Some("Patina LUT Texture"),
        size: Extent3d {
            width: LUT_WIDTH,
            height: Paint::COUNT as u32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: LUT_FORMAT,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let lut_view = lut_texture.create_view(&Default::default());
    let lut_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Patina LUT Bind Group Layout"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: false },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let lut_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("Patina LUT Bind Group"),
        layout: &lut_bgl,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(&lut_view),
        }],
    });

    // Hull style ramp: same LUT pattern (fragment-only texture, no
    // sampler), one row per `Hull::style` index, one column per
    // edge-distance (t) step — baked CPU-side (`hull_ramp::bake_ramp`), the
    // shader just samples it.
    let hull_styles_texture = device.create_texture(&TextureDescriptor {
        label: Some("Hull Styles Texture"),
        size: Extent3d {
            width: HULL_STYLES_WIDTH,
            height: HULL_STYLES_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: HULL_STYLES_FORMAT,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let hull_styles_view = hull_styles_texture.create_view(&Default::default());
    let hull_styles_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("Hull Styles Bind Group Layout"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: false },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let hull_styles_bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("Hull Styles Bind Group"),
        layout: &hull_styles_bgl,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(&hull_styles_view),
        }],
    });

    let fill_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Tile Fill Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Tile Fill Pipeline Layout"),
            bind_group_layouts: &[Some(&lut_bgl), Some(&strength_bgl), Some(&hull_styles_bgl)],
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
                        format: Uint32,
                        offset: std::mem::offset_of!(FillVertex, paint) as u64,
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
                format: color_format,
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
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(concat!(
            env!("OUT_DIR"),
            "/tile_line.wgsl"
        )))),
    });
    let line_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Tile Line Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Tile Line Pipeline Layout"),
            bind_group_layouts: &[
                Some(&line_widths_bgl),
                Some(&lut_bgl),
                Some(&strength_bgl),
                Some(&hull_styles_bgl),
            ],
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
                        format: Uint32,
                        offset: std::mem::offset_of!(LineVertex, paint) as u64,
                        shader_location: 2,
                    },
                ],
            })],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &line_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(ColorTargetState {
                format: color_format,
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

    let accuracy_circle_mesh = accuracy_circle::build_mesh(device);
    let accuracy_circle_fill_pipeline = accuracy_circle::build_fill_pipeline(device, color_format);
    let accuracy_circle_edge_pipeline = accuracy_circle::build_edge_pipeline(device, color_format);

    let unit_quad_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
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
                format: color_format,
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
                format: color_format,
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

    Pipelines {
        strength_bgl,
        strength_pipeline,
        hull_fill_bgl,
        hull_fill_pipeline,
        hull_debug_pipeline,

        shape_atlas,
        style_row_texture,
        shape_pass_bgl,
        shape_pass_pipeline,

        checkerboard_pipeline,
        checkerboard_vertex_buffer,
        checkerboard_index_buffer,
        checkerboard_index_count,
        checkerboard_transform_buffer,
        checkerboard_transform_bind_group,

        unit_quad_vertex_buffer,
        unit_quad_index_buffer,

        mask_pipeline,

        band_overlay_pipeline,

        fill_pipeline,

        accuracy_circle_mesh,
        accuracy_circle_fill_pipeline,
        accuracy_circle_edge_pipeline,

        lut_texture,
        lut_bind_group,
        palette_srgb_target,

        hull_styles_texture,
        hull_styles_bind_group,

        line_pipeline,
        line_widths_buffer,
        line_widths_bind_group,
    }
}

/// One `set_hulls` call's own CPU build cost, split by phase — a caller
/// with a perf sink reports these directly rather than timing the FFI call
/// from outside, which couldn't tell the two apart.
pub struct HullBuildTimings {
    pub fill_build: Duration,
    /// `None` when the debug overlay is disabled: nothing was built.
    pub debug_build: Option<Duration>,
}

/// One `set_shapes` call's own cost and what the shape path is holding
/// afterwards: what a perf sink needs to tell a slow push apart from a full
/// atlas or a style table churning its rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShapePushStats {
    /// Shapes in the push, placed or not.
    pub shapes: usize,
    /// Shapes traced, outlined and baked this push — the rest were retained.
    pub arrivals: usize,
    /// What those arrivals cost together, and the worst single one.
    pub build_total: Duration,
    pub build_max: Duration,
    /// Bytes written into the bake atlas this push.
    pub upload_bytes: u64,
    /// What the atlas is holding once the push settles.
    pub atlas: shape_atlas::AtlasOccupancy,
    /// Shapes the atlas had no room for. Retried on the next push.
    pub unplaced: usize,
    /// Bakes the cache is holding, and the grid texels in them.
    pub retained: shape_cache::ShapeCacheStats,
    /// Child blocks and arc records the drawn set carries.
    pub child_blocks: usize,
    pub arcs: usize,
    /// Style rows baked this push, what that cost, and how many are live.
    pub rows_baked: usize,
    pub row_bake: Duration,
    pub rows_in_use: usize,
    /// Shapes that paint nothing: no style row was free for their stack.
    pub unstyled: usize,
    /// Stroke records in the shared buffer, and the ones dropped past the
    /// per-stack cap.
    pub strokes: usize,
    pub strokes_dropped: usize,
    /// Fills dropped past the per-stack cap.
    pub fills_dropped: usize,
    /// Instances the pass draws.
    pub instances: usize,
}

/// One `render`/`render_offscreen` call's stage breakdown — the input a
/// perf sink needs to split a slow frame into a cause, since the call's own
/// total (map-ffi's `map_render` dur_us) can't tell tile upload, pass
/// encoding, and present/poll apart. `Engine` doesn't log anywhere itself,
/// like `HullBuildTimings`; a caller reads `Engine::last_frame_timings`
/// after the call and reports it to its own sink (`map-ffi`'s
/// `PATINA_PERF`). No marker field: markers are a Flutter-side overlay
/// (`map_project_points`), never drawn inside this engine.
#[derive(Clone, Copy, Default)]
pub struct FrameTimings {
    /// `prepare_frame`'s tile-cache bookkeeping — resident-set walk, cache
    /// begin/evict, drawn-set widening, stencil-ref assignment, the
    /// per-frame uniform buffer writes — everything in that call except the
    /// upload loop, timed separately below.
    pub prepare_frame: Duration,
    /// Sum of every `GpuTile::upload` call this frame: new vertex/index
    /// buffers for tiles that finished decoding (off-thread) since the last
    /// frame. Zero on a frame with nothing newly loaded.
    pub tile_upload: Duration,
    /// Tiles uploaded this frame (`tile_upload`'s N) — distinguishes one
    /// slow upload from many small ones landing together.
    pub tile_upload_count: usize,
    /// `encode_pass`'s patina (strength-field) draw.
    pub strength_pass: Duration,
    /// `encode_pass`'s hull-fill draw — same wgpu render pass as
    /// `strength_pass` (disjoint channels of one target, see the module
    /// doc), timed separately since the two are conceptually different work.
    pub hull_pass: Duration,
    /// `encode_pass`'s "Tile Pass": checkerboard + mask pre-pass + every
    /// drawn tile's fill/line draws + band overlay — the basemap content, one
    /// wgpu pass for stencil-ownership reasons (see the module doc). The
    /// accuracy circle and the hull debug outlines are in the shape pass.
    pub basemap_pass: Duration,
    /// `encode_pass`'s "Shape Pass": the shape draw, then the accuracy circle
    /// and the hull debug outlines, which stay topmost.
    pub shape_pass: Duration,
    /// `get_current_texture` wait, surface route only — stays zero for the
    /// lifetime of an offscreen `Engine` (never on that path).
    pub surface_acquire: Duration,
    /// Command-buffer submit plus whichever wait actually blocks the
    /// caller: `queue.present` on the surface route, `device.poll` on the
    /// offscreen route. Encoding itself is CPU-only; this is where GPU
    /// back-pressure (a full swapchain, a still-busy device) would show up.
    pub submit_and_present: Duration,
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

    /// Builds an `Engine` with no `Surface` — the iOS external-texture route
    /// (`map-ffi`'s `ios.rs`): renders into a caller-supplied pool of
    /// externally-owned textures instead of a window (see
    /// `set_offscreen_targets`/`render_offscreen`), colour format fixed at
    /// `Bgra8Unorm` to match the imported `CVPixelBuffer`s. Starts with no
    /// targets: `render_offscreen` returns `None` (logged) until
    /// `set_offscreen_targets` is called.
    pub async fn new_offscreen(width: u32, height: u32) -> Self {
        let instance = Instance::default();
        let (_adapter, gpu) = request_adapter_and_device(&instance, None).await;

        let stencil_view = create_stencil_view(&gpu.device, width, height);
        let pipelines = build_pipelines(&gpu.device, TextureFormat::Bgra8Unorm);
        let (strength_view, strength_bind_group) = strength_field::create_strength_target(
            &gpu.device,
            width,
            height,
            &pipelines.strength_bgl,
        );

        Self::from_parts(
            Target::Offscreen {
                targets: Vec::new(),
                current: 0,
            },
            gpu,
            stencil_view,
            strength_view,
            strength_bind_group,
            pipelines,
        )
    }

    /// The wgpu device backing this `Engine` — `map-ffi`'s iOS offscreen
    /// init path needs it to import externally-owned textures (IOSurfaces)
    /// after construction, before calling `set_offscreen_targets`.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// `true` if this `Engine` was built by `new_offscreen` (no `Surface`)
    /// rather than `new`/`new_from_raw`.
    pub fn is_offscreen(&self) -> bool {
        matches!(self.target, Target::Offscreen { .. })
    }

    /// Hands the imported render targets to an offscreen `Engine` (built via
    /// `new_offscreen`) — `render_offscreen` round-robins over them,
    /// replacing whatever was set before. Contract: these textures are the
    /// caller's own; `resize` only reconfigures internal sizing (the
    /// stencil view), never this pool — a size change means importing a
    /// fresh pool and calling this again (`map-ffi`'s `map_set_ios_targets`).
    pub fn set_offscreen_targets(&mut self, targets: Vec<(wgpu::Texture, TextureView)>) {
        self.target = Target::Offscreen {
            targets,
            current: 0,
        };
    }

    /// Shared construction tail of `new`/`new_from_raw`: adapter, device,
    /// pipelines, and buffers for an already-created surface.
    async fn from_instance_and_surface(
        instance: Instance,
        surface: Surface<'static>,
        width: u32,
        height: u32,
    ) -> Self {
        let (adapter, gpu) = request_adapter_and_device(&instance, Some(&surface)).await;

        let mut config = surface.get_default_config(&adapter, width, height).unwrap();
        // iOS rendered at 60Hz with 1, 120Hz with 2.
        config.desired_maximum_frame_latency = 2;
        surface.configure(&gpu.device, &config);

        let stencil_view = create_stencil_view(&gpu.device, config.width, config.height);
        let pipelines = build_pipelines(&gpu.device, config.format);
        let (strength_view, strength_bind_group) = strength_field::create_strength_target(
            &gpu.device,
            config.width,
            config.height,
            &pipelines.strength_bgl,
        );

        log::info!("config format: {:?}", config.format);
        Self::from_parts(
            Target::Surface { surface, config },
            gpu,
            stencil_view,
            strength_view,
            strength_bind_group,
            pipelines,
        )
    }

    /// Assembles an `Engine` from its target (surface or offscreen) plus the
    /// device/pipelines every constructor builds the same way — shared tail
    /// of `from_instance_and_surface`/`new_offscreen` so the two paths can't
    /// drift apart on anything but the target itself.
    fn from_parts(
        target: Target,
        gpu: GpuDevice,
        stencil_view: TextureView,
        strength_view: TextureView,
        strength_bind_group: BindGroup,
        pipelines: Pipelines,
    ) -> Self {
        let loaded = crate::style_file::embedded();
        let engine = Engine {
            target,
            device: gpu.device,
            queue: gpu.queue,

            stencil_view,

            strength_bgl: pipelines.strength_bgl,
            strength_view,
            strength_bind_group,
            strength_pipeline: pipelines.strength_pipeline,
            patina_mesh: None,
            patina_anchor: DVec2::ZERO,

            hull_retained: hull_fill::RetainedHulls::new(),
            hull_fill_bgl: pipelines.hull_fill_bgl,
            hull_fill_pipeline: pipelines.hull_fill_pipeline,
            hull_fill_set: None,
            hulls: Vec::new(),

            shape_atlas: pipelines.shape_atlas,
            shape_cache: shape_cache::ShapeCache::new(),
            style_rows: style_rows::StyleRows::new(pipelines.palette_srgb_target),
            style_row_texture: pipelines.style_row_texture,
            shape_pass_bgl: pipelines.shape_pass_bgl,
            shape_pass_pipeline: pipelines.shape_pass_pipeline,
            shape_pass_set: None,
            last_shapes: Vec::new(),
            last_stacks: Vec::new(),

            hull_debug_pipeline: pipelines.hull_debug_pipeline,
            hull_debug_lines: None,
            hull_debug_enabled: false,
            hull_styles: hulls::DEFAULT_HULL_STYLES.to_vec(),
            hull_styles_texture: pipelines.hull_styles_texture,
            hull_styles_bind_group: pipelines.hull_styles_bind_group,

            checkerboard_pipeline: pipelines.checkerboard_pipeline,
            checkerboard_vertex_buffer: pipelines.checkerboard_vertex_buffer,
            checkerboard_index_buffer: pipelines.checkerboard_index_buffer,
            checkerboard_index_count: pipelines.checkerboard_index_count,
            checkerboard_transform_buffer: pipelines.checkerboard_transform_buffer,
            checkerboard_transform_bind_group: pipelines.checkerboard_transform_bind_group,
            checkerboard_enabled: false,
            anchor: mesh::anchor_world(),

            unit_quad_vertex_buffer: pipelines.unit_quad_vertex_buffer,
            unit_quad_index_buffer: pipelines.unit_quad_index_buffer,

            mask_pipeline: pipelines.mask_pipeline,

            band_overlay_pipeline: pipelines.band_overlay_pipeline,
            band_overlay_enabled: false,
            last_band_log: None,

            fill_pipeline: pipelines.fill_pipeline,

            accuracy_circle_mesh: pipelines.accuracy_circle_mesh,
            accuracy_circle_fill_pipeline: pipelines.accuracy_circle_fill_pipeline,
            accuracy_circle_edge_pipeline: pipelines.accuracy_circle_edge_pipeline,
            location: None,
            location_visible: false,

            lut_texture: pipelines.lut_texture,
            lut_bind_group: pipelines.lut_bind_group,
            palette_srgb_target: pipelines.palette_srgb_target,
            palette: loaded.colors,
            theme: loaded
                .theme
                .map(|rgb| patina::Theme::from_srgb(rgb, loaded.theme_contrast.unwrap_or_default()))
                .unwrap_or_default(),

            line_pipeline: pipelines.line_pipeline,
            line_widths_buffer: pipelines.line_widths_buffer,
            line_widths_bind_group: pipelines.line_widths_bind_group,

            tile_source: None,
            tile_cache: TileCache::new(),
            content_activity: Activity::Settled,
            last_frame_timings: FrameTimings::default(),

            gpu_timestamp_support: gpu.timestamp_support,
            gpu_timing: None,
            gpu_timing_enabled: false,
            last_gpu_pass_timings: None,
        };
        engine.rebake_lut();
        engine.write_hull_ramp_texture();
        engine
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

    /// Replaces every palette row's colour and rebakes the LUT — takes effect
    /// from the next frame. Row order is `Paint`'s (see `Paint::ALL`).
    pub fn set_palette(&mut self, colors: &[[f32; 3]; Paint::COUNT]) {
        self.palette = *colors;
        self.rebake_lut();
    }

    /// Replaces the active theme and rebakes the LUT — takes effect from the
    /// next frame.
    pub fn set_theme(&mut self, theme: patina::Theme) {
        self.theme = theme;
        self.rebake_lut();
    }

    /// Sets the whole base palette from one colour: re-resolves the
    /// embedded palette.txt derivation with the `land` base swapped to
    /// `rgb` — every chained base/row follows, authored offsets intact.
    /// The current theme is untouched. Takes effect from the next frame.
    pub fn set_base_color(&mut self, rgb: [f32; 3]) {
        let loaded = crate::style_file::embedded_with_base(rgb);
        self.set_palette(&loaded.colors);
    }

    /// Bakes the LUT from the current palette/theme and uploads it wholesale.
    fn rebake_lut(&self) {
        let lut = patina::bake_lut(&self.palette, &self.theme, self.palette_srgb_target);
        self.queue.write_texture(
            TexelCopyTextureInfo {
                texture: &self.lut_texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &lut,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(LUT_WIDTH * 4),
                rows_per_image: Some(Paint::COUNT as u32),
            },
            Extent3d {
                width: LUT_WIDTH,
                height: Paint::COUNT as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Reconfigures for a new physical-px size: the surface (on the surface
    /// path) or just internal sizing on an offscreen path (imported targets
    /// stay the caller's problem — see `set_offscreen_targets`), plus the
    /// stencil attachment either way. A zero dimension is ignored entirely.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if let Target::Surface { surface, config } = &mut self.target {
            config.width = width;
            config.height = height;
            surface.configure(&self.device, config);
        }
        self.stencil_view = create_stencil_view(&self.device, width, height);
        let (strength_view, strength_bind_group) =
            strength_field::create_strength_target(&self.device, width, height, &self.strength_bgl);
        self.strength_view = strength_view;
        self.strength_bind_group = strength_bind_group;
    }

    /// Replaces the patina strength field wholesale — every call rebuilds
    /// the GPU mesh from `cells`. An empty slice clears it (the strength
    /// pass then just clears to 0 each frame). `cells`' rings are trusted
    /// as-is, validated before the FFI boundary (or, in the desktop
    /// harness, by the caller).
    pub fn set_patina_cells(&mut self, cells: &[PatinaCell]) {
        let (mesh, anchor) = strength_field::build_patina_mesh(&self.device, cells);
        self.patina_mesh = mesh;
        self.patina_anchor = anchor;
    }

    /// Replaces the engine's hull set — content-keyed retention
    /// (`hull_fill::RetainedHulls`) reuses any hull whose full field set
    /// (including its ring) is unchanged, tessellates only what's new, and
    /// frees what's gone, independent lifetime from the patina cell set
    /// (`set_patina_cells`). An empty slice clears it (G/B/A then just read
    /// back the strength pass's clear). `hulls`' rings are trusted as-is,
    /// validated before the FFI boundary (or, in the desktop harness, by
    /// the caller). Returns this call's own CPU build cost (fill vs. debug)
    /// — `Engine` doesn't log anywhere itself; a caller with its own perf
    /// sink (`map-ffi`'s `PATINA_PERF`) reports it.
    pub fn set_hulls(&mut self, hulls: &[Hull]) -> HullBuildTimings {
        let fill_start = Instant::now();
        self.hull_fill_set = self
            .hull_retained
            .push(&self.device, hulls, &self.hull_fill_bgl);
        self.hulls = hulls.to_vec();
        let fill_build = fill_start.elapsed();

        let debug_build = if self.hull_debug_enabled {
            let start = Instant::now();
            self.hull_debug_lines =
                hull_debug::build_lines(&self.device, hulls, self.hull_retained.reference());
            Some(start.elapsed())
        } else {
            self.hull_debug_lines = None;
            None
        };

        HullBuildTimings {
            fill_build,
            debug_build,
        }
    }

    /// Last `set_hulls` call's hull list. Dev/diagnostic surface — no
    /// product-API stability guarantee.
    pub fn hulls(&self) -> &[Hull] {
        &self.hulls
    }

    /// Replaces the engine's shape set. Geometry keys the retained bake and a
    /// stack's fills key its style row, so an unchanged shape is never rebuilt
    /// and a departed one frees its regions. An empty slice clears everything.
    /// Independent of `set_hulls`. Returns the push's cost for a perf sink.
    pub fn set_shapes(&mut self, shapes: &[Shape], stacks: &[StyleStack]) -> ShapePushStats {
        self.last_shapes = shapes.to_vec();
        self.last_stacks = stacks.to_vec();

        let geometry: Vec<Hull> = shapes
            .iter()
            .map(|shape| Hull::from(&shape.geometry))
            .collect();
        let keys: Vec<shape_cache::ShapeKey> = geometry.iter().map(Into::into).collect();
        self.shape_cache
            .reconcile(&geometry, self.shape_atlas.allocator());

        let mut upload_bytes = 0u64;
        for (region, strip, grid) in self.shape_cache.pending_uploads() {
            self.shape_atlas.upload(&self.queue, &region, grid);
            if let Some(strip) = strip {
                self.shape_atlas.upload_children(&self.queue, &strip, grid);
            }
            upload_bytes += shape_atlas::upload_bytes(grid, strip.is_some());
        }
        self.shape_cache.clear_pending();

        // Only a stack some placed shape actually paints with earns a row.
        let mut used = vec![false; stacks.len()];
        for (shape, key) in shapes.iter().zip(&keys) {
            if self.shape_cache.get(key).is_some()
                && let Some(slot) = used.get_mut(shape.style as usize)
            {
                *slot = true;
            }
        }
        let rows = self.style_rows.reconcile(stacks, &used);
        for (row, texels) in &rows.uploads {
            self.style_row_texture.upload(&self.queue, *row, texels);
        }

        let mut instances = Vec::with_capacity(shapes.len());
        let mut arcs: Vec<shape_bake::BakeArc> = Vec::new();
        let mut child_blocks = 0usize;
        let mut unstyled = 0usize;
        for (shape, key) in shapes.iter().zip(&keys) {
            let Some(cached) = self.shape_cache.get(key) else {
                continue;
            };
            let Some(row) = rows.row_of.get(shape.style as usize).copied().flatten() else {
                unstyled += 1;
                continue;
            };
            let arc_base = arcs.len() as u32;
            arcs.extend_from_slice(&cached.grid.arcs);
            child_blocks += cached.grid.children.len();
            instances.push(shape_pass::ShapeInstance::new(
                cached,
                arc_base,
                row,
                rows.stroke_run[shape.style as usize],
                shape.opacity,
            ));
        }

        let build = self.shape_cache.build();
        let occupancy = self.shape_atlas.occupancy();
        let stats = ShapePushStats {
            shapes: shapes.len(),
            arrivals: build.arrivals,
            build_total: build.total,
            build_max: build.max,
            upload_bytes,
            atlas: occupancy,
            unplaced: self.shape_cache.unplaced(),
            retained: self.shape_cache.stats(),
            child_blocks,
            arcs: arcs.len(),
            rows_baked: rows.uploads.len(),
            rows_in_use: rows.rows_in_use,
            row_bake: rows.bake,
            unstyled: unstyled + rows.over_cap,
            strokes: rows.strokes.len(),
            strokes_dropped: rows.strokes_dropped,
            fills_dropped: rows.fills_dropped,
            instances: instances.len(),
        };

        self.shape_pass_set = (!instances.is_empty()).then(|| {
            shape_pass::upload_set(
                &self.device,
                &self.shape_pass_bgl,
                &self.shape_atlas.view,
                &self.style_row_texture.view,
                &self.style_row_texture.sampler,
                instances,
                arcs,
                rows.strokes,
            )
        });
        stats
    }

    /// Last `set_shapes` call's shapes and stacks. A rejected push never
    /// reaches the engine, so these always describe what is on screen.
    /// Dev/diagnostic surface, no API stability guarantee.
    pub fn shapes(&self) -> (&[Shape], &[StyleStack]) {
        (&self.last_shapes, &self.last_stacks)
    }

    /// Dev dial: sets the texel count every shape bakes at, drops every
    /// retained bake and re-pushes the last `set_shapes` call, so the change
    /// shows at once. With nothing pushed it just stores the count.
    pub fn set_bake_texels_across(&mut self, texels_across: u32) -> ShapePushStats {
        self.shape_cache
            .set_texels_across(texels_across, self.shape_atlas.allocator());
        let shapes = self.last_shapes.clone();
        let stacks = self.last_stacks.clone();
        self.set_shapes(&shapes, &stacks)
    }

    /// The texel count every shape currently bakes at. Dev surface.
    pub fn bake_texels_across(&self) -> u32 {
        self.shape_cache.texels_across()
    }

    /// Replaces the engine's location fix wholesale: `None` clears it. The
    /// accuracy-circle pass and the puck vertex query both take effect from
    /// the next frame/call; the circle also requires `location_visible` (see
    /// `set_location_visible`).
    pub fn set_location(&mut self, location: Option<LocationPuck>) {
        self.location = location;
    }

    /// Current location fix, `None` before the first `set_location` call or
    /// after a clear -- read by the puck vertex query (`puck::dot_vertices`/
    /// `cone_vertices`), independent of `location_visible`.
    pub fn location(&self) -> Option<&LocationPuck> {
        self.location.as_ref()
    }

    /// Toggles whether the accuracy-circle pass may draw (default off): the
    /// location-puck dot widget's own lifecycle switch. The circle draws
    /// only while this is `true` AND a location is set — an unmounted dot
    /// with `setLocation` still landing leaves the fix warm but nothing
    /// drawn anywhere.
    pub fn set_location_visible(&mut self, visible: bool) {
        self.location_visible = visible;
    }

    /// Sets the dev hull debug-outline overlay on/off (default off): three
    /// bright line loops per hull (data ring, moved polygon, natural
    /// outline) over the normal render, for eyeballing the shader's fill
    /// edge against an independent boundary. Building the lines costs real
    /// work, so `set_hulls` only does it while this is on; turning it on
    /// here builds them immediately for the current hull set rather than
    /// waiting for the next `set_hulls` call. Dev diagnostic — never
    /// exposed through FFI.
    pub fn set_hull_debug_outlines(&mut self, enabled: bool) {
        self.hull_debug_enabled = enabled;
        if enabled && self.hull_debug_lines.is_none() {
            self.hull_debug_lines =
                hull_debug::build_lines(&self.device, &self.hulls, self.hull_retained.reference());
        }
    }

    /// Replaces the hull style table wholesale, one `HullStyleEntry` per
    /// index (indexed by `Hull::style`). An empty slice resets to the
    /// built-in default (`hulls::DEFAULT_HULL_STYLES`) rather than
    /// clearing to nothing — unlike `set_hulls`/`set_patina_cells`, an
    /// empty table has no useful meaning. Bakes and rewrites
    /// `hull_styles_texture`, effective next frame. Returns the bake's own
    /// wall time — `Engine` doesn't log anywhere itself; a caller with its
    /// own perf sink (`map-ffi`'s `PATINA_PERF`) reports it.
    pub fn set_hull_styles(&mut self, styles: &[HullStyleEntry]) -> Duration {
        self.hull_styles = if styles.is_empty() {
            hulls::DEFAULT_HULL_STYLES.to_vec()
        } else {
            styles.to_vec()
        };
        let start = Instant::now();
        self.write_hull_ramp_texture();
        start.elapsed()
    }

    /// Bakes `hull_styles` (`hull_ramp::bake_ramp`) and uploads the ramp to
    /// `hull_styles_texture` wholesale, all 256x256 texels — rows beyond
    /// `hull_styles.len()` bake all-zero, so an unset index reads alpha 0
    /// (invisible, no special casing needed). Shared by `from_parts` (the
    /// default table's initial bake) and `set_hull_styles`.
    fn write_hull_ramp_texture(&self) {
        let ramp = hull_ramp::bake_ramp(&self.hull_styles);
        self.queue.write_texture(
            TexelCopyTextureInfo {
                texture: &self.hull_styles_texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &ramp,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(HULL_STYLES_WIDTH * 4),
                rows_per_image: Some(HULL_STYLES_HEIGHT),
            },
            Extent3d {
                width: HULL_STYLES_WIDTH,
                height: HULL_STYLES_HEIGHT,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Tile-load activity as of the last `prepare_frame`.
    pub fn content_activity(&self) -> Activity {
        self.content_activity
    }

    /// Stage breakdown of the last `render`/`render_offscreen` call — see
    /// `FrameTimings`. Stale (unchanged) fields after a frame that skipped a
    /// stage, e.g. an occluded surface never reaching `encode_pass`.
    pub fn last_frame_timings(&self) -> FrameTimings {
        self.last_frame_timings
    }

    /// What this engine's device can measure on the GPU clock — fixed at
    /// creation, so a caller can report it once per run.
    pub fn gpu_timestamp_support(&self) -> GpuTimestampSupport {
        self.gpu_timestamp_support
    }

    /// Turns GPU timestamp recording on or off. The first enable allocates
    /// the ring, which is then kept; a no-op where unsupported.
    pub fn set_gpu_timing(&mut self, enabled: bool) {
        if !self.gpu_timestamp_support.timestamps {
            return;
        }
        if enabled && self.gpu_timing.is_none() {
            self.gpu_timing = Some(GpuTiming::new(
                &self.device,
                &self.queue,
                self.gpu_timestamp_support.inside_passes,
            ));
        }
        self.gpu_timing_enabled = enabled;
    }

    /// The last render call's GPU timings, `None` most frames. `frame_lag`
    /// names the frame each result describes.
    pub fn last_gpu_pass_timings(&self) -> Option<GpuPassTimings> {
        self.last_gpu_pass_timings
    }

    /// Claims this frame's timestamp queries — `None` when off, unsupported,
    /// or the slot is busy; the frame then encodes as if uninstrumented.
    fn gpu_timing_begin_frame(&mut self) -> Option<FrameQueries> {
        if !self.gpu_timing_enabled {
            return None;
        }
        self.gpu_timing.as_mut()?.begin_frame()
    }

    /// Advances the ring: the submitted frame becomes resolvable, resolves
    /// start their async reads, finished reads are collected. The poll is
    /// non-blocking — never add a wait here: useless for frame sync, and it
    /// trips a wgpu-hal 30 Android fence bug (frame-sync-research.md).
    fn gpu_timing_after_submit(&mut self) {
        let Some(timing) = self.gpu_timing.as_mut() else {
            return;
        };
        timing.start_readback();
        if timing.has_pending()
            && let Err(err) = self.device.poll(wgpu::PollType::Poll)
        {
            log::warn!("Engine: gpu-timing poll failed: {err:?}");
        }
        let collected = timing.collect();
        // Collected either way, so slots switched off mid-flight drain back
        // to the ring; reported only while the switch is on, so turning it
        // off silences the results immediately rather than a frame later.
        if self.gpu_timing_enabled {
            self.last_gpu_pass_timings = collected;
        }
    }

    /// Draws one frame with `camera`'s current pose. Returns `true` if the caller
    /// should request another redraw soon, `false` if nothing further is needed right
    /// now (the surface is occluded). Logs and returns `false` if this `Engine` is
    /// offscreen — use `render_offscreen` there instead.
    pub fn render(&mut self, camera: &Camera) -> bool {
        // Never carried across frames: a caller reading `None` must not see
        // the previous frame's GPU numbers reported twice.
        self.last_gpu_pass_timings = None;
        let setup = self.prepare_frame(camera);

        let acquire_start = Instant::now();
        let acquired = match &self.target {
            Target::Surface { surface, .. } => surface.get_current_texture(),
            Target::Offscreen { .. } => {
                log::error!(
                    "Engine::render: called on an offscreen engine; use render_offscreen instead"
                );
                return false;
            }
        };
        self.last_frame_timings.surface_acquire = acquire_start.elapsed();

        match acquired {
            Cst::Success(frame) | Cst::Suboptimal(frame) => {
                let view = frame.texture.create_view(&Default::default());
                let cmd = self.encode_pass(camera, &setup, &view);
                let present_start = Instant::now();
                self.queue.submit([cmd]);
                self.queue.present(frame);
                self.last_frame_timings.submit_and_present = present_start.elapsed();
                // After present, so the instrumentation's own bookkeeping
                // can't land inside `submit_and_present`.
                self.gpu_timing_after_submit();
                true
            }
            Cst::Timeout => true,
            Cst::Occluded => false,
            Cst::Lost | Cst::Outdated => {
                let Target::Surface { surface, config } = &self.target else {
                    unreachable!("target matched Surface above")
                };
                surface.configure(&self.device, config);
                true
            }
            Cst::Validation => panic!("Validation error in Surface::get_current_texture"),
        }
    }

    /// Renders into the next pool texture (round-robin over
    /// `set_offscreen_targets`' pool), then blocks until the GPU finishes —
    /// required on iOS: Metal doesn't order across command queues, and
    /// Flutter samples the pixel buffer on its own queue during raster, so
    /// the CPU can't return early. The surface path stays wait-free (see
    /// `render`). Returns the index rendered into, or `None` (logged) if
    /// not offscreen or no targets are set.
    pub fn render_offscreen(&mut self, camera: &Camera) -> Option<usize> {
        // See `render`: never carried across frames.
        self.last_gpu_pass_timings = None;
        let setup = self.prepare_frame(camera);

        let index = {
            let Target::Offscreen { targets, current } = &mut self.target else {
                log::error!(
                    "Engine::render_offscreen: called on a surface-mode engine; use render instead"
                );
                return None;
            };
            if targets.is_empty() {
                log::error!("Engine::render_offscreen: no offscreen targets set");
                return None;
            }
            *current = (*current + 1) % targets.len();
            *current
        };

        // Cloned (cheap: wgpu resource handles are `Arc`-backed) rather than
        // borrowed, so this view doesn't keep `self.target` borrowed across
        // the `&mut self` call below (`encode_pass` writes stage timings).
        let view = {
            let Target::Offscreen { targets, .. } = &self.target else {
                unreachable!("target matched Offscreen above")
            };
            targets[index].1.clone()
        };
        let cmd = self.encode_pass(camera, &setup, &view);
        let submit_start = Instant::now();
        let submission_index = self.queue.submit([cmd]);

        // Required: see this fn's doc. 100ms is generous headroom over a
        // normal frame budget; a real timeout here means the GPU is stuck.
        const OFFSCREEN_POLL_TIMEOUT: Duration = Duration::from_millis(100);
        if let Err(err) = self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission_index),
            timeout: Some(OFFSCREEN_POLL_TIMEOUT),
        }) {
            log::error!("Engine::render_offscreen: device.poll failed: {err:?}");
        }
        // Submit + the poll-wait above: the offscreen route's equivalent of
        // the surface route's `submit_and_present` (see that field's doc) —
        // this engine never acquires a surface, so `surface_acquire` stays
        // zero for its whole lifetime.
        self.last_frame_timings.submit_and_present = submit_start.elapsed();

        // The wait above already fenced this frame, so any resolve that rode
        // along in it is readable here at no extra cost — this route reports
        // the previous frame (`frame_lag = 1`), the shortest lag the deferred
        // resolve allows. Outside the timed span, so instrumentation can't
        // inflate `submit_present_us`.
        self.gpu_timing_after_submit();

        Some(index)
    }

    /// Updates the tile cache from the source's completed loads, issues
    /// fresh requests for missing tiles, and computes this frame's drawn
    /// set / stencil refs / mask order — everything `render`/
    /// `render_offscreen` need before touching a render target. Runs
    /// unconditionally, whether or not a frame actually gets drawn (e.g. an
    /// occluded surface still keeps tiles flowing).
    fn prepare_frame(&mut self, camera: &Camera) -> FrameSetup {
        let now = Instant::now();
        let resident = tiles::resident_set(camera);
        self.tile_cache.begin_frame(&resident);

        let mut tile_upload = Duration::ZERO;
        let mut tile_upload_count = 0usize;
        if let Some(source) = &self.tile_source {
            // Drain before issuing, so freed in-flight slots refill this
            // same frame.
            for (id, outcome) in source.drain_completed() {
                match outcome {
                    LoadOutcome::Loaded(tile_mesh) => {
                        let upload_start = Instant::now();
                        let gpu_tile = GpuTile::upload(&self.device, &tile_mesh);
                        tile_upload += upload_start.elapsed();
                        tile_upload_count += 1;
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
            self.content_activity = self.tile_cache.activity(&resident, now);
        } else {
            // No source: nothing will ever arrive, so never worth staying awake for.
            self.content_activity = Activity::Settled;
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
            widths[class.paint() as usize][0] = half_width_local;
        }
        widths[Paint::Debug as usize][0] =
            (DEBUG_LINE_WIDTH_PX as f64 * 0.5 / camera.scale()) as f32;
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

        // Bookkeeping = everything above minus the upload loop, timed on its
        // own since it's the one part whose cost scales with GPU work
        // rather than resident-set size.
        self.last_frame_timings.prepare_frame = now.elapsed().saturating_sub(tile_upload);
        self.last_frame_timings.tile_upload = tile_upload;
        self.last_frame_timings.tile_upload_count = tile_upload_count;

        FrameSetup {
            resident,
            drawn,
            mask_order,
            stencil_refs,
        }
    }

    /// Records the shared tile-pass command buffer (checkerboard, mask
    /// pre-pass, fills, lines, band overlay) for `view` — the same passes
    /// for both surface and offscreen routes (see `render`/
    /// `render_offscreen`). Only frame acquisition, submission, and
    /// present/wait differ, and stay in each caller.
    fn encode_pass(
        &mut self,
        camera: &Camera,
        setup: &FrameSetup,
        view: &TextureView,
    ) -> wgpu::CommandBuffer {
        // This frame's GPU timestamp queries, or `None` when instrumentation
        // is off/unsupported/still busy — then every descriptor below carries
        // `timestamp_writes: None` and the frame encodes as it always has.
        let queries = self.gpu_timing_begin_frame();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        // Earlier frames' timestamps are copied out here, at the top of a
        // later command buffer than the one that wrote them — required, see
        // `gpu_timing`'s module doc.
        if let Some(timing) = self.gpu_timing.as_mut()
            && timing.has_sampled()
        {
            timing.resolve_sampled(&mut encoder);
        }
        {
            // Strength pass: renders every frame, before the tile pass, so the
            // tile shaders below read this frame's field, not a stale one.
            // Clears to 0 unconditionally (a set change or camera move must
            // never leave last frame's texel behind), then draws the current
            // cell mesh, if any.
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Strength Field Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.strength_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: queries.zip(self.gpu_timing.as_ref()).map(|(q, t)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: t.query_set(),
                        beginning_of_pass_write_index: Some(q.strength_hull_begin()),
                        end_of_pass_write_index: Some(q.strength_hull_end()),
                    }
                }),
                ..Default::default()
            });

            let strength_start = Instant::now();
            if let Some(mesh) = &self.patina_mesh {
                pass.set_pipeline(&self.strength_pipeline);
                let transform = strength_field::patina_transform(camera, self.patina_anchor);
                pass.set_immediates(0, bytemuck::bytes_of(&transform));
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
            self.last_frame_timings.strength_pass = strength_start.elapsed();

            // Splits this shared pass's GPU time into its strength half and
            // its hull half. Only where the adapter can write a timestamp
            // mid-pass at all (`TIMESTAMP_QUERY_INSIDE_PASSES`) — elsewhere
            // the pass is reported combined, which the support line records.
            if let Some(mid) = queries.and_then(|q| q.strength_hull_mid())
                && let Some(timing) = self.gpu_timing.as_ref()
            {
                pass.write_timestamp(timing.query_set(), mid);
            }

            // Channel masks make cells/hulls draw order irrelevant between
            // the two (disjoint write masks) — cells-then-hulls anyway.
            let hull_start = Instant::now();
            let hull_pass = self
                .hull_fill_set
                .as_ref()
                .map(|set| (&self.hull_fill_pipeline, &set.bind_group, set.hull_count));
            if let Some((pipeline, bind_group, hull_count)) = hull_pass {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, Some(bind_group), &[]);
                let transform = hulls::hull_transform(camera, self.hull_retained.reference());
                pass.set_immediates(0, bytemuck::bytes_of(&transform));
                pass.set_vertex_buffer(0, self.unit_quad_vertex_buffer.slice(..));
                pass.set_index_buffer(
                    self.unit_quad_index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(0..UNIT_QUAD_INDICES.len() as u32, 0, 0..hull_count);
            }
            self.last_frame_timings.hull_pass = hull_start.elapsed();
        }
        let basemap_start = Instant::now();
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Tile Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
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
                timestamp_writes: queries.zip(self.gpu_timing.as_ref()).map(|(q, t)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: t.query_set(),
                        beginning_of_pass_write_index: Some(q.basemap_begin()),
                        end_of_pass_write_index: Some(q.basemap_end()),
                    }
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
            for &id in &setup.mask_order {
                let stencil_ref = setup.stencil_refs[&id];
                pass.set_stencil_reference(stencil_ref as u32);
                for child in owned_children(&setup.drawn, id) {
                    let transform = band_overlay_transform(camera, child);
                    pass.set_immediates(0, bytemuck::bytes_of(&transform));
                    pass.draw_indexed(0..UNIT_QUAD_INDICES.len() as u32, 0, 0..1);
                }
            }

            // All drawn fills before any drawn line — see the module
            // doc on why this is done across tiles, not per tile.
            pass.set_pipeline(&self.fill_pipeline);
            pass.set_bind_group(0, Some(&self.lut_bind_group), &[]);
            pass.set_bind_group(1, Some(&self.strength_bind_group), &[]);
            pass.set_bind_group(2, Some(&self.hull_styles_bind_group), &[]);
            for &id in &setup.drawn {
                let Some(gpu_tile) = self.tile_cache.get(id) else {
                    continue; // drawn only ever holds cached ids; defensive.
                };
                let Some(fill) = &gpu_tile.fill else {
                    continue;
                };
                pass.set_stencil_reference(setup.stencil_refs[&id] as u32);
                let transform = tile_transform(camera, id);
                pass.set_immediates(0, bytemuck::bytes_of(&transform));
                pass.set_vertex_buffer(0, fill.vertex_buffer.slice(..));
                pass.set_index_buffer(fill.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..fill.index_count, 0, 0..1);
            }

            pass.set_pipeline(&self.line_pipeline);
            pass.set_bind_group(0, Some(&self.line_widths_bind_group), &[]);
            pass.set_bind_group(1, Some(&self.lut_bind_group), &[]);
            pass.set_bind_group(2, Some(&self.strength_bind_group), &[]);
            pass.set_bind_group(3, Some(&self.hull_styles_bind_group), &[]);
            for &id in &setup.drawn {
                let Some(gpu_tile) = self.tile_cache.get(id) else {
                    continue; // drawn only ever holds cached ids; defensive.
                };
                let Some(line) = &gpu_tile.line else {
                    continue; // e.g. a tile with no roads/waterways.
                };
                pass.set_stencil_reference(setup.stencil_refs[&id] as u32);
                let transform = tile_transform(camera, id);
                pass.set_immediates(0, bytemuck::bytes_of(&transform));
                pass.set_vertex_buffer(0, line.vertex_buffer.slice(..));
                pass.set_index_buffer(line.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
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
                for &id in &setup.resident {
                    if !setup.drawn.contains(&id) {
                        continue;
                    }
                    let Some(color) = band_tint(id.z) else {
                        continue; // Base level: stays unobscured.
                    };
                    for child in owned_children(&setup.drawn, id) {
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
        self.last_frame_timings.basemap_pass = basemap_start.elapsed();

        let shape_start = Instant::now();
        {
            // Shape pass: the same colour and stencil attachments as the tile
            // pass, both loaded, so shapes composite over the finished
            // basemap. Its own pass so the device can time it on its own.
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Shape Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.stencil_view,
                    depth_ops: None,
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                }),
                timestamp_writes: queries.zip(self.gpu_timing.as_ref()).map(|(q, t)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: t.query_set(),
                        beginning_of_pass_write_index: Some(q.shape_begin()),
                        end_of_pass_write_index: Some(q.shape_end()),
                    }
                }),
                ..Default::default()
            });

            if let Some(set) = &self.shape_pass_set {
                pass.set_pipeline(&self.shape_pass_pipeline);
                pass.set_bind_group(0, Some(&set.bind_group), &[]);
                let immediate = self.shape_immediate(camera);
                pass.set_immediates(0, bytemuck::bytes_of(&immediate));
                pass.set_vertex_buffer(0, self.unit_quad_vertex_buffer.slice(..));
                pass.set_index_buffer(
                    self.unit_quad_index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(0..UNIT_QUAD_INDICES.len() as u32, 0, 0..set.instance_count);
            }

            // Accuracy circle: topmost real content, after every tile layer
            // and every shape, so it never sits under patina/hulls. Fill then
            // edge, same order the tile passes use for their own fill-then-
            // line content. Gated on location_visible: the dot widget's
            // attach/detach switch, independent of the puck vertex query.
            if self.location_visible
                && let Some(location) = &self.location
            {
                pass.set_pipeline(&self.accuracy_circle_fill_pipeline);
                let immediate = accuracy_circle::fill_immediate(camera, location);
                pass.set_immediates(0, bytemuck::bytes_of(&immediate));
                pass.set_vertex_buffer(0, self.accuracy_circle_mesh.fill_vertex_buffer.slice(..));
                pass.set_index_buffer(
                    self.accuracy_circle_mesh.fill_index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(0..self.accuracy_circle_mesh.fill_index_count, 0, 0..1);

                pass.set_pipeline(&self.accuracy_circle_edge_pipeline);
                let immediate = accuracy_circle::edge_immediate(camera, location);
                pass.set_immediates(0, bytemuck::bytes_of(&immediate));
                pass.set_vertex_buffer(0, self.accuracy_circle_mesh.edge_vertex_buffer.slice(..));
                pass.draw(0..self.accuracy_circle_mesh.edge_vertex_count, 0..1);
            }

            // Dev hull debug-outline overlay: last of all, so its line loops
            // sit on top of the finished basemap and every shape.
            if self.hull_debug_enabled
                && let Some((buffer, count)) = &self.hull_debug_lines
            {
                pass.set_pipeline(&self.hull_debug_pipeline);
                let transform = hulls::hull_transform(camera, self.hull_retained.reference());
                pass.set_immediates(0, bytemuck::bytes_of(&transform));
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..*count, 0..1);
            }
        }
        self.last_frame_timings.shape_pass = shape_start.elapsed();
        encoder.finish()
    }

    /// Renders the current shape set through the pass's readback entry point
    /// and hands back every pixel of a `size`x`size` float target: the
    /// shader's own normalised depth in R, the reference-relative world
    /// position it measured in GB, and 1 in A wherever an instance covered
    /// the pixel. The acceptance check's window onto the real shader.
    #[cfg(test)]
    fn read_shape_depth(&mut self, camera: &Camera, size: u32) -> Vec<[f32; 4]> {
        const FORMAT: TextureFormat = TextureFormat::Rgba32Float;
        const CHANNELS: u32 = 4;
        let bytes_per_row = size * CHANNELS * 4;

        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some("Shape Depth Readback Target"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shape Depth Readback Buffer"),
            size: (bytes_per_row * size) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let pipeline = shape_pass::build_depth_pipeline(&self.device, &self.shape_pass_bgl, FORMAT);

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Shape Depth Readback Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            if let Some(set) = &self.shape_pass_set {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, Some(&set.bind_group), &[]);
                let immediate = self.shape_immediate(camera);
                pass.set_immediates(0, bytemuck::bytes_of(&immediate));
                pass.set_vertex_buffer(0, self.unit_quad_vertex_buffer.slice(..));
                pass.set_index_buffer(
                    self.unit_quad_index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(0..UNIT_QUAD_INDICES.len() as u32, 0, 0..set.instance_count);
            }
        }
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(size),
                },
            },
            Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("the readback submission completes");
        let pixels: Vec<[f32; 4]> = {
            let view = readback.slice(..).get_mapped_range().expect("mapped");
            bytemuck::cast_slice::<u8, f32>(&view)
                .chunks_exact(CHANNELS as usize)
                .map(|px| [px[0], px[1], px[2], px[3]])
                .collect()
        };
        readback.unmap();
        pixels
    }

    /// The shape pass's immediate block for this frame: the shape set's own
    /// anchor transform plus the camera scales a live stroke width resolves
    /// against.
    fn shape_immediate(&self, camera: &Camera) -> shape_pass::ShapeImmediate {
        let reference = self.shape_cache.reference();
        shape_pass::ShapeImmediate::new(
            camera,
            reference,
            crate::camera::world_units_per_metre(world_y_to_lat(reference.y)),
        )
    }
}

/// Per-frame tile-cache/mask-ownership state computed once by
/// `Engine::prepare_frame`, consumed by `Engine::encode_pass` — shared by
/// both the surface and offscreen render paths.
struct FrameSetup {
    resident: Vec<TileId>,
    drawn: HashSet<TileId>,
    mask_order: Vec<TileId>,
    stencil_refs: HashMap<TileId, u8>,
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
/// reserved for unowned/background. `n` is `drawn.len()`, bounded by the
/// resident-set cap regardless of ancestor widening (each resident tile
/// contributes at most one deduped entry) — asserted, not handled.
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

/// One `log::info!` line of LOD readout: per-band resident tile counts,
/// then view depth (world units and metres) and effective zoom at the
/// screen centre and top-edge midpoint, then the band bias.
/// Metres/world-unit uses the camera centre's latitude (Web Mercator's
/// local scale there).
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

// Offscreen path: construction + round-robin target cycling on a real
// headless wgpu device (`compatible_surface: None`) — CI installs lavapipe
// (mesa-vulkan-drivers) for a working adapter. The surface path has no
// equivalent test: `Target::Surface` needs a real window/layer handle,
// which can't be constructed headlessly.
#[cfg(test)]
mod offscreen_tests {
    use super::*;
    use crate::camera::{Camera, Pose, Viewport};

    fn test_camera() -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: 14.5,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(64.0, 64.0),
        )
    }

    /// Allocates `count` plain render-attachment textures on `engine`'s own
    /// device, matching the format `new_offscreen` builds its pipelines
    /// for — standing in for Swift's imported IOSurfaces, which need a real
    /// device (not available headless) to exercise.
    fn dummy_targets(engine: &Engine, count: usize) -> Vec<(wgpu::Texture, TextureView)> {
        (0..count)
            .map(|_| {
                let texture = engine.device().create_texture(&TextureDescriptor {
                    label: Some("offscreen test target"),
                    size: Extent3d {
                        width: 64,
                        height: 64,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Bgra8Unorm,
                    usage: TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let view = texture.create_view(&Default::default());
                (texture, view)
            })
            .collect()
    }

    #[test]
    fn new_offscreen_has_no_targets_and_render_offscreen_is_a_no_op() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        assert!(engine.is_offscreen());

        let camera = test_camera();
        assert_eq!(engine.render_offscreen(&camera), None);
    }

    #[test]
    fn render_offscreen_round_robins_over_the_pool_after_set_offscreen_targets() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let targets = dummy_targets(&engine, 3);
        engine.set_offscreen_targets(targets);

        let camera = test_camera();
        let indices: Vec<usize> = (0..6)
            .map(|_| engine.render_offscreen(&camera).expect("targets are set"))
            .collect();

        assert_eq!(indices, vec![1, 2, 0, 1, 2, 0]);
    }

    #[test]
    fn gpu_timing_is_off_until_asked_for_and_reports_nothing_meanwhile() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        engine.set_offscreen_targets(dummy_targets(&engine, 1));

        let camera = test_camera();
        engine.render_offscreen(&camera);
        assert_eq!(engine.last_gpu_pass_timings(), None);
    }

    /// A frame's timestamps are resolved in the NEXT frame's command buffer
    /// (see `gpu_timing`'s module doc), and the offscreen route's
    /// post-submit wait fences that resolve — so this route reports the
    /// previous frame, every frame. Adapters that can't measure at all
    /// (`timestamps=0`) simply report nothing.
    ///
    /// Runs past a full lap of the ring: slots that leaked would silently
    /// stop the measurements, and re-using a query block has to stay legal.
    #[test]
    fn gpu_timing_on_the_offscreen_route_reports_the_previous_frame() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let support = engine.gpu_timestamp_support();
        engine.set_offscreen_targets(dummy_targets(&engine, 1));
        // Both passes must actually draw: an empty pass writes no
        // end-of-pass timestamp on Apple GPUs, and such frames are
        // deliberately dropped rather than reported as zero.
        engine.set_patina_cells(&[PatinaCell {
            ring: vec![[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]],
            strength: 200,
        }]);
        engine.toggle_checkerboard();
        engine.set_gpu_timing(true);

        let camera = test_camera();
        // Comfortably more than one lap of the ring, whatever its size.
        let reported: Vec<GpuPassTimings> = (0..16)
            .filter_map(|_| {
                engine.render_offscreen(&camera);
                engine.last_gpu_pass_timings()
            })
            .collect();

        if !support.timestamps {
            assert!(
                reported.is_empty(),
                "nothing to report without TIMESTAMP_QUERY"
            );
            return;
        }
        assert!(
            !reported.is_empty(),
            "a timestamp-capable adapter ({}) must report the frames it waited for",
            support.backend
        );
        assert!(
            reported.iter().any(|t| t.frame_lag == 1),
            "the waiting route reads back the frame before the one it waited on"
        );
        for timings in reported {
            assert!(
                timings.frame_lag >= 1,
                "a frame can never carry its own numbers: the resolve is a \
                 command buffer behind"
            );
            assert_eq!(
                timings.strength_us.is_some(),
                support.inside_passes,
                "the split appears exactly where the adapter can measure it"
            );
            assert_eq!(timings.hull_us.is_some(), support.inside_passes);
        }
    }

    /// Switching off silences the results at once, including the frame
    /// still in flight when the switch flipped — its slot drains back into
    /// the ring unreported.
    #[test]
    fn gpu_timing_switched_back_off_stops_reporting() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        engine.set_offscreen_targets(dummy_targets(&engine, 1));
        engine.toggle_checkerboard();
        let camera = test_camera();

        engine.set_gpu_timing(true);
        engine.render_offscreen(&camera);
        engine.set_gpu_timing(false);
        for _ in 0..4 {
            engine.render_offscreen(&camera);
            assert_eq!(engine.last_gpu_pass_timings(), None);
        }
    }

    #[test]
    fn set_offscreen_targets_replaces_the_pool_and_resets_the_round_robin() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let camera = test_camera();

        engine.set_offscreen_targets(dummy_targets(&engine, 3));
        assert_eq!(engine.render_offscreen(&camera), Some(1));

        // A fresh pool (e.g. `map_set_ios_targets`'s resize path) starts the
        // round-robin over again rather than continuing where the old pool
        // left off.
        engine.set_offscreen_targets(dummy_targets(&engine, 2));
        assert_eq!(engine.render_offscreen(&camera), Some(1));
        assert_eq!(engine.render_offscreen(&camera), Some(0));
    }

    #[test]
    fn render_on_an_offscreen_engine_logs_and_returns_false() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let camera = test_camera();

        assert!(!engine.render(&camera));
    }

    #[test]
    fn set_patina_cells_populates_then_clearing_empties_the_mesh() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        assert!(engine.patina_mesh.is_none(), "starts with no patina mesh");

        let cell = PatinaCell {
            ring: vec![[0.0, 0.0], [0.001, 0.0], [0.001, 0.001]],
            strength: 200,
        };
        engine.set_patina_cells(&[cell]);
        assert!(engine.patina_mesh.is_some(), "a real cell builds a mesh");

        engine.set_patina_cells(&[]);
        assert!(engine.patina_mesh.is_none(), "an empty set clears the mesh");
    }

    #[test]
    fn render_offscreen_draws_fine_with_and_without_a_patina_mesh() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        engine.set_offscreen_targets(dummy_targets(&engine, 1));
        let camera = test_camera();

        // Empty-set frame: the strength pass still runs (clear only).
        assert_eq!(engine.render_offscreen(&camera), Some(0));

        engine.set_patina_cells(&[PatinaCell {
            ring: vec![[0.5, 0.5], [0.501, 0.5], [0.501, 0.501]],
            strength: 255,
        }]);
        assert_eq!(engine.render_offscreen(&camera), Some(0));
    }

    #[test]
    fn set_hulls_populates_then_clearing_empties_the_fill_resources() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        assert!(
            engine.hull_fill_set.is_none(),
            "starts with no fill resources"
        );

        let hull = Hull {
            ring: vec![[0.0, 0.0], [0.001, 0.0], [0.001, 0.001], [0.0, 0.001]],
            rings: 2.5,
            style: 0,
            brush: 0.0,
            align: HullAlign::Inside,
            fit: HullFit::Adjusting,
            spread: 1.0,
        };
        engine.set_hulls(&[hull]);
        assert!(
            engine.hull_fill_set.is_some(),
            "a real hull builds fill resources"
        );

        engine.set_hulls(&[]);
        assert!(
            engine.hull_fill_set.is_none(),
            "an empty set clears the fill resources"
        );
    }

    /// One convex hull, cheap to build repeatedly across these tests.
    fn one_hull() -> Hull {
        Hull {
            ring: vec![[0.0, 0.0], [0.001, 0.0], [0.001, 0.001], [0.0, 0.001]],
            rings: 1.0,
            style: 0,
            brush: 0.0,
            align: HullAlign::Inside,
            fit: HullFit::Adjusting,
            spread: 1.0,
        }
    }

    #[test]
    fn set_hulls_builds_no_debug_lines_while_the_overlay_is_disabled() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        assert!(!engine.hull_debug_enabled, "disabled by default");

        let timings = engine.set_hulls(&[one_hull()]);
        assert!(
            engine.hull_debug_lines.is_none(),
            "no debug resources built while disabled"
        );
        assert!(
            timings.debug_build.is_none(),
            "no debug timing reported while disabled"
        );
    }

    #[test]
    fn set_hulls_builds_debug_lines_only_once_the_overlay_is_enabled() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        engine.set_hull_debug_outlines(true);
        let timings = engine.set_hulls(&[one_hull()]);
        assert!(
            engine.hull_debug_lines.is_some(),
            "debug resources built while enabled"
        );
        assert!(
            timings.debug_build.is_some(),
            "debug timing reported while enabled"
        );
    }

    #[test]
    fn toggling_debug_on_lazily_builds_lines_for_the_current_hull_set() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        engine.set_hulls(&[one_hull()]);
        assert!(
            engine.hull_debug_lines.is_none(),
            "still disabled: nothing built yet"
        );

        engine.set_hull_debug_outlines(true);
        assert!(
            engine.hull_debug_lines.is_some(),
            "toggling on builds lines for the hulls already pushed"
        );
    }

    #[test]
    fn toggling_debug_on_with_no_hulls_builds_nothing() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        engine.set_hull_debug_outlines(true);
        assert!(
            engine.hull_debug_lines.is_none(),
            "nothing to draw yet, so nothing is built"
        );
    }

    #[test]
    fn render_offscreen_draws_fine_with_and_without_hulls() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        engine.set_offscreen_targets(dummy_targets(&engine, 1));
        let camera = test_camera();

        // Empty-set frame: the strength pass still runs (clear only), no
        // hull resources yet.
        assert_eq!(engine.render_offscreen(&camera), Some(0));

        engine.set_hulls(&[Hull {
            ring: vec![[0.5, 0.5], [0.501, 0.5], [0.501, 0.501], [0.5, 0.501]],
            rings: 1.0,
            style: 0,
            brush: 0.0,
            align: HullAlign::Inside,
            fit: HullFit::Adjusting,
            spread: 1.0,
        }]);
        assert_eq!(engine.render_offscreen(&camera), Some(0));
    }

    /// One demo stack: a rim-inward gradient with a rim stroke and a ring
    /// deeper in — the shape of style the app pushes.
    fn demo_stack() -> StyleStack {
        StyleStack {
            fills: vec![Fill::Gradient {
                edge: [200, 60, 40, 255],
                interior: [20, 140, 160, 0],
                curve: HullCurve::Linear,
                span: 0,
                hue: HullHueDirection::Shortest,
            }],
            strokes: vec![
                Stroke {
                    offset: 0.0,
                    width: Length::Px(2.0),
                    rgba: [255, 255, 255, 220],
                    align: StrokeAlign::Inside,
                },
                Stroke {
                    offset: 0.5,
                    width: Length::Px(1.5),
                    rgba: [255, 220, 120, 180],
                    align: StrokeAlign::Centre,
                },
            ],
        }
    }

    /// A small square shape at `(cx, cy)`, half-span `half` world units.
    fn square_shape(cx: f64, cy: f64, half: f64, style: u32) -> Shape {
        Shape {
            geometry: ShapeGeometry {
                ring: vec![
                    [cx - half, cy - half],
                    [cx + half, cy - half],
                    [cx + half, cy + half],
                    [cx - half, cy + half],
                ],
                brush: half * 0.2,
                align: HullAlign::Inside,
                fit: HullFit::Adjusting,
                spread: 1.0,
            },
            style,
            opacity: 1.0,
        }
    }

    #[test]
    fn set_shapes_retains_unchanged_shapes_and_frees_departed_ones() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let stacks = vec![demo_stack()];
        let a = square_shape(0.5, 0.5, 1e-4, 0);
        let b = square_shape(0.5006, 0.5, 1e-4, 0);

        let first = engine.set_shapes(&[a.clone(), b.clone()], &stacks);
        assert_eq!(first.shapes, 2);
        assert_eq!(first.arrivals, 2, "both shapes are new");
        assert_eq!(first.instances, 2);
        assert_eq!(first.rows_baked, 1, "one stack, one row");
        assert_eq!(first.rows_in_use, 1);
        assert!(first.upload_bytes > 0 && first.atlas.regions > 0);

        let again = engine.set_shapes(&[a.clone(), b.clone()], &stacks);
        assert_eq!(again.arrivals, 0, "nothing was re-traced or re-baked");
        assert_eq!(again.upload_bytes, 0, "and nothing was re-uploaded");
        assert_eq!(again.rows_baked, 0, "nor the row rebaked");
        assert_eq!(again.atlas, first.atlas, "the atlas is holding the same");

        let departed = engine.set_shapes(std::slice::from_ref(&a), &stacks);
        assert_eq!(departed.instances, 1);
        assert!(
            departed.atlas.slot_texels < first.atlas.slot_texels,
            "b's regions went back to the allocator"
        );

        let cleared = engine.set_shapes(&[], &stacks);
        assert_eq!(cleared.instances, 0);
        assert_eq!(cleared.atlas.regions, 0, "an empty push frees everything");
        assert_eq!(cleared.rows_in_use, 0, "and every style row with it");
        assert!(engine.shape_pass_set.is_none());
    }

    #[test]
    fn set_bake_texels_across_rebakes_the_last_push_at_the_new_count() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let stacks = vec![demo_stack()];
        let shapes = vec![
            square_shape(0.5, 0.5, 1e-4, 0),
            square_shape(0.5006, 0.5, 1e-4, 0),
        ];
        let first = engine.set_shapes(&shapes, &stacks);
        assert_eq!(first.instances, 2);
        let old_grid_texels = first.retained.grid_texels;

        let new_count = engine.bake_texels_across() * 2;
        let stats = engine.set_bake_texels_across(new_count);
        assert_eq!(engine.bake_texels_across(), new_count);
        assert_eq!(
            stats.instances, 2,
            "the last push re-instances at the new count"
        );
        assert_eq!(stats.arrivals, 2, "every retained shape rebakes");
        assert_ne!(
            stats.retained.grid_texels, old_grid_texels,
            "the new count changes how many texels are retained"
        );
    }

    #[test]
    fn set_bake_texels_across_with_nothing_pushed_does_not_panic() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let new_count = engine.bake_texels_across() * 2;
        let stats = engine.set_bake_texels_across(new_count);
        assert_eq!(engine.bake_texels_across(), new_count);
        assert_eq!(stats.shapes, 0);
        assert_eq!(stats.arrivals, 0);
        assert_eq!(stats.instances, 0);
        assert_eq!(stats.retained, shape_cache::ShapeCacheStats::default());
        assert!(engine.shape_pass_set.is_none());
    }

    #[test]
    fn a_shape_whose_stack_found_no_row_is_left_unstyled_and_counted() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let shapes = vec![
            square_shape(0.5, 0.5, 1e-4, 0),
            square_shape(0.5006, 0.5, 1e-4, 7),
        ];

        // Style 7 does not exist in a one-entry table.
        let stats = engine.set_shapes(&shapes, &[demo_stack()]);
        assert_eq!(stats.shapes, 2);
        assert_eq!(stats.instances, 1);
        assert_eq!(stats.unstyled, 1);
    }

    #[test]
    fn render_offscreen_draws_fine_with_and_without_shapes() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        engine.set_offscreen_targets(dummy_targets(&engine, 1));
        let camera = test_camera();

        // Empty-set frame: the shape pass still runs, drawing nothing.
        assert_eq!(engine.render_offscreen(&camera), Some(0));

        engine.set_shapes(
            &[square_shape(0.5, 0.5, 2e-4, 0)],
            std::slice::from_ref(&demo_stack()),
        );
        assert_eq!(engine.render_offscreen(&camera), Some(0));

        // The accuracy circle and the debug outlines draw in this pass, so
        // both encode against its attachments.
        engine.set_location(Some(LocationPuck {
            world: DVec2::new(0.5, 0.5),
            radius_world: 1e-4,
            heading_deg: None,
        }));
        engine.set_location_visible(true);
        engine.set_hulls(&[one_hull()]);
        engine.set_hull_debug_outlines(true);
        assert_eq!(engine.render_offscreen(&camera), Some(0));

        engine.set_shapes(&[], &[]);
        assert_eq!(engine.render_offscreen(&camera), Some(0));
    }

    #[test]
    fn gpu_timing_reports_the_shape_pass_once_shapes_are_pushed() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let support = engine.gpu_timestamp_support();
        engine.set_offscreen_targets(dummy_targets(&engine, 1));
        // Every pass has to draw: an empty one writes no end-of-pass
        // timestamp on Apple GPUs, and such readings are dropped.
        engine.set_patina_cells(&[PatinaCell {
            ring: vec![[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]],
            strength: 200,
        }]);
        engine.set_shapes(
            &[square_shape(0.5, 0.5, 2e-4, 0)],
            std::slice::from_ref(&demo_stack()),
        );
        engine.toggle_checkerboard();
        engine.set_gpu_timing(true);

        let camera = test_camera();
        let reported: Vec<GpuPassTimings> = (0..16)
            .filter_map(|_| {
                engine.render_offscreen(&camera);
                engine.last_gpu_pass_timings()
            })
            .collect();

        if !support.timestamps {
            assert!(reported.is_empty(), "nothing to report without timestamps");
            return;
        }
        assert!(
            reported.iter().any(|t| t.shape_us.is_some()),
            "a drawing shape pass has to report its own span ({})",
            support.backend
        );
    }

    /// The world span every readback shape is scaled to, and the camera zoom
    /// that lays that span across most of the target — big enough that the
    /// bake's own texels are several pixels apart, so a pixel's read is not
    /// hidden by the grid being finer than the screen.
    const READBACK_SPAN_WORLD: f64 = 1e-4;
    const READBACK_ZOOM: f64 = 10.75;
    const READBACK_SIZE: u32 = 128;

    /// How far the shader may sit from the CPU read it mirrors, as a
    /// fraction of depth: the same stored halves feeding f32 arithmetic
    /// instead of f64, over a lever arm the read bounds at a couple of
    /// texels.
    const SHADER_MIRROR_SLACK_DEPTH: f64 = 1e-4;

    /// `ring` recentred on the map's middle and scaled so its widest axis
    /// spans `READBACK_SPAN_WORLD`, brushed at `brush` of that span.
    fn readback_geometry(ring: &[[f64; 2]], brush: f64) -> ShapeGeometry {
        let points: Vec<DVec2> = ring.iter().map(|&[x, y]| DVec2::new(x, y)).collect();
        let min = points
            .iter()
            .copied()
            .fold(DVec2::splat(f64::MAX), DVec2::min);
        let max = points
            .iter()
            .copied()
            .fold(DVec2::splat(f64::MIN), DVec2::max);
        let scale = READBACK_SPAN_WORLD / (max - min).max_element();
        let centre = (min + max) * 0.5;
        ShapeGeometry {
            ring: points
                .iter()
                .map(|p| {
                    let local = (*p - centre) * scale;
                    [0.5 + local.x, 0.5 + local.y]
                })
                .collect(),
            brush: READBACK_SPAN_WORLD * brush,
            align: HullAlign::Inside,
            fit: HullFit::Adjusting,
            spread: 1.0,
        }
    }

    /// The acceptance check: the shader's own per-pixel depth against the
    /// exact distance to the shape it was baked from. Runs the real pass
    /// through a float target, so what is compared is what the draw computes.
    #[test]
    fn the_shaders_depth_matches_the_exact_distance_to_every_test_shape() {
        let mut engine = pollster::block_on(Engine::new_offscreen(READBACK_SIZE, READBACK_SIZE));
        let camera = Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: READBACK_ZOOM,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(READBACK_SIZE as f64, READBACK_SIZE as f64),
        );

        let mut families: Vec<(String, Vec<[f64; 2]>)> = shape_test_shapes::fits_rings()
            .into_iter()
            .map(|(name, ring)| (name.to_string(), ring))
            .collect();
        families.push(("square".into(), shape_test_shapes::square_ring(1.0)));

        let mut worst = Vec::new();
        for (name, ring) in families {
            for brush in [0.02, 0.08] {
                let geometry = readback_geometry(&ring, brush);
                let stats = engine.set_shapes(
                    &[Shape {
                        geometry: geometry.clone(),
                        style: 0,
                        opacity: 1.0,
                    }],
                    std::slice::from_ref(&demo_stack()),
                );
                assert_eq!(stats.instances, 1, "{name} at brush {brush} must draw");

                let hull = Hull::from(&geometry);
                let reference = engine.shape_cache.reference();
                let cached = engine
                    .shape_cache
                    .get(&shape_cache::ShapeKey::from(&hull))
                    .expect("the shape is retained");
                let (depth, origin, texel) = (cached.depth, cached.grid.origin, cached.grid.texel);
                let span = DVec2::new(cached.grid.width as f64, cached.grid.height as f64) * texel;
                let local = Hull {
                    ring: hull
                        .ring
                        .iter()
                        .map(|&[x, y]| [x - reference.x, y - reference.y])
                        .collect(),
                    ..hull.clone()
                };
                let (pieces, elements) = shape_bake::resolve(&local);

                let grid = cached.grid.clone();
                let pixels = engine.read_shape_depth(&camera, READBACK_SIZE);
                let mut error: f64 = 0.0;
                let mut drift: f64 = 0.0;
                let mut checked = 0usize;
                for pixel in pixels {
                    if pixel[3] < 1.0 {
                        continue;
                    }
                    let p = DVec2::new(pixel[1] as f64, pixel[2] as f64);
                    // Only inside the grid: past it the read extrapolates a
                    // border texel's wall, which the bake promises nothing
                    // about.
                    if p.cmplt(origin).any() || p.cmpgt(origin + span).any() {
                        continue;
                    }
                    checked += 1;
                    let distance = shape_bake::outline_distance(p, &elements);
                    let want = if shape_bake::coverage(p, &pieces) > 0.0 {
                        distance
                    } else {
                        -distance
                    } / depth;
                    error = error.max((pixel[0] as f64 - want).abs());
                    let cpu = shape_bake::candidate_distance(&grid, p) / depth;
                    drift = drift.max((pixel[0] as f64 - cpu).abs());
                }
                assert!(checked > 500, "{name} at brush {brush} covered too little");
                // The read's own hard bound: the nearest of the four texels
                // sits within a couple of spacings of the query, and this
                // shape's own texel size fixes how much depth one spacing is
                // worth.
                let bound = shape_bake::BAKE_CANDIDATE_ERROR_BOUND_TEXELS * texel / depth;
                worst.push((format!("{name}@{brush}"), error, drift, checked, bound));
            }
        }

        for (name, error, drift, checked, _) in &worst {
            println!(
                "readback {name}: worst {error:.5} of depth vs the shape, \
                 {drift:.5} vs the CPU read, over {checked} pixels"
            );
        }
        for (name, error, drift, _, bound) in &worst {
            assert!(
                *drift <= SHADER_MIRROR_SLACK_DEPTH,
                "{name}: the shader drifted {drift} from the CPU read it mirrors"
            );
            assert!(
                *error <= *bound,
                "{name}: worst depth error {error} exceeds the read's bound {bound}"
            );
        }
    }

    #[test]
    fn set_hull_styles_empty_resets_to_the_default() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        assert_eq!(engine.hull_styles, hulls::DEFAULT_HULL_STYLES);

        let custom = HullStyleEntry::new([1, 2, 3, 4], [5, 6, 7, 8], 0);
        engine.set_hull_styles(&[custom]);
        assert_eq!(engine.hull_styles, vec![custom]);

        engine.set_hull_styles(&[]);
        assert_eq!(engine.hull_styles, hulls::DEFAULT_HULL_STYLES);
    }

    #[test]
    fn set_hull_styles_then_render_offscreen_succeeds() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        engine.set_offscreen_targets(dummy_targets(&engine, 1));
        let camera = test_camera();

        engine.set_hull_styles(&[
            HullStyleEntry::new([10, 20, 30, 200], [40, 50, 60, 255], 0),
            HullStyleEntry::new([40, 50, 60, 255], [10, 20, 30, 200], 1),
        ]);

        assert_eq!(engine.render_offscreen(&camera), Some(0));
    }
}

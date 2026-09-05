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
mod mesh;
mod ramp;
mod shape_atlas;
// The CPU-side read (`candidate_distance` and everything under it) is what
// the shape shader mirrors and what the bake's own tests measure against; the
// draw path itself never calls it.
#[allow(dead_code)]
mod shape_bake;
mod shape_bake_pool;
mod shape_cache;
mod shape_field;
mod shape_outline;
mod shape_pass;
mod shape_path;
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
pub use ramp::{HullCurve, HullHueDirection};
pub use shape_atlas::AtlasOccupancy;
pub use shape_cache::ShapeCacheStats;
pub use shape_outline::HullFit;
pub use shapes::{Fill, HullAlign, Length, Shape, ShapeGeometry, Stroke, StrokeAlign, StyleStack};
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

/// Bytes of immediate data the fill/line/mask/strength pipelines carry:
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

    /// The shape path: one shared bake atlas, the retained per-shape build
    /// products keyed on geometry, the style rows keyed on fills, and the
    /// drawn set's draw resources (`None` while nothing is drawn).
    shape_atlas: shape_atlas::ShapeAtlas,
    shape_cache: shape_cache::ShapeCache,
    style_rows: style_rows::StyleRows,
    style_row_texture: style_rows::StyleRowTexture,
    shape_pass_bgl: wgpu::BindGroupLayout,
    shape_pass_pipeline: RenderPipeline,
    shape_pass_set: Option<shape_pass::ShapePassSet>,
    /// The field path: the layer array the fields live in, which shape holds
    /// which layer, and the pipeline that draws them. `shape_field_shapes` is
    /// what the reconcile matches against — one entry per drawn instance, in
    /// the same order.
    shape_field_layers: shape_field::FieldLayers,
    shape_fields: shape_field::ShapeFields,
    shape_field_bgl: wgpu::BindGroupLayout,
    shape_field_pipeline: RenderPipeline,
    shape_field_shapes: Vec<shape_field::FieldShape>,
    /// One retained entry per drawn instance, in the same order as
    /// `shape_field_shapes` — what `shape_quad_screen_px` rebuilds this
    /// frame's quads from.
    shape_quad_shapes: Vec<DrawnShapeQuad>,
    /// Set when the draw set is rebuilt, so the next reconcile refills the
    /// records even where no field moved.
    shape_fields_stale: bool,
    /// Where queued bakes run.
    shape_bake: Box<dyn shape_bake_pool::ShapeBakeSource>,
    /// The latest push, in paint order, and the set actually being drawn —
    /// the last wanted set whose on-screen shapes had all landed. The
    /// generations say whether the two are the same set.
    wanted: Vec<WantedShape>,
    drawn: Vec<WantedShape>,
    wanted_generation: u64,
    drawn_generation: u64,
    /// What the drawn set's rebuild reads out of the latest style reconcile.
    shape_rows: ShapeStyleRows,
    /// Counts the last draw-set rebuild produced, for a push's stats.
    draw_set: DrawSetStats,
    /// Bake-atlas bytes written since the last push read them.
    shape_upload_bytes: u64,
    /// World box the camera's ground quad covered on the last frame; `None`
    /// before the first, where every shape counts as on screen.
    ground_bounds: Option<(DVec2, DVec2)>,
    /// Last `set_shapes` call's own arguments, kept so the dev bake-density
    /// dial (`set_bake_texels_across`) can re-run the same push at a new
    /// count without the caller resupplying it.
    last_shapes: Vec<Shape>,
    last_stacks: Vec<StyleStack>,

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
    /// Tile-load and shape-bake activity as of the last `prepare_frame`;
    /// `Settled` until then.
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

    shape_atlas: shape_atlas::ShapeAtlas,
    style_row_texture: style_rows::StyleRowTexture,
    shape_pass_bgl: wgpu::BindGroupLayout,
    shape_pass_pipeline: RenderPipeline,
    shape_field_layers: shape_field::FieldLayers,
    shape_field_bgl: wgpu::BindGroupLayout,
    shape_field_pipeline: RenderPipeline,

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

    // The shape pass carries its frame and strokes from vertex to fragment
    // in thirteen flat variables (`VsOut` in shape_pass.wgsl); every other
    // shader passes one. The iOS Simulator's Metal device offers 15, where
    // wgpu's default request (16) gets refused outright, so ask for what is
    // used and no more.
    let required_limits = wgpu::Limits {
        max_inter_stage_shader_variables: 13,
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
    let shape_atlas = shape_atlas::ShapeAtlas::new(device);
    let style_row_texture = style_rows::StyleRowTexture::new(device);
    let shape_pass_bgl = shape_pass::bind_group_layout(device);
    let shape_pass_pipeline = shape_pass::build_pipeline(device, &shape_pass_bgl, color_format);
    let shape_field_layers = shape_field::FieldLayers::new(device);
    let shape_field_bgl = shape_pass::field_bind_group_layout(device);
    let shape_field_pipeline = shape_pass::build_field_pipeline(device, &shape_field_bgl);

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
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("tile_fill.wgsl"))),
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

    let fill_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Tile Fill Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Tile Fill Pipeline Layout"),
            bind_group_layouts: &[Some(&lut_bgl), Some(&strength_bgl)],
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
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!("tile_line.wgsl"))),
    });
    let line_pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Tile Line Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Tile Line Pipeline Layout"),
            bind_group_layouts: &[Some(&line_widths_bgl), Some(&lut_bgl), Some(&strength_bgl)],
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

        shape_atlas,
        style_row_texture,
        shape_pass_bgl,
        shape_pass_pipeline,
        shape_field_layers,
        shape_field_bgl,
        shape_field_pipeline,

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

        line_pipeline,
        line_widths_buffer,
        line_widths_bind_group,
    }
}

/// One shape as a push wants it drawn: the key its bake is retained under,
/// its paint, and the world box its ring covers — the stand-in for a bbox
/// that only exists once the shape has been baked, and within a brush of it.
#[derive(Clone)]
struct WantedShape {
    key: shape_cache::ShapeKey,
    style: u32,
    opacity: f32,
    ring_min: DVec2,
    ring_max: DVec2,
}

/// What a draw-set rebuild reads out of the latest style reconcile: the row
/// each stack paints from, its run in the stroke buffer, and that buffer.
#[derive(Default)]
struct ShapeStyleRows {
    row_of: Vec<Option<u32>>,
    stroke_run: Vec<(u32, u32)>,
    strokes: Vec<style_rows::StrokeRecord>,
}

/// What the last draw-set rebuild produced.
#[derive(Clone, Copy, Default)]
struct DrawSetStats {
    instances: usize,
    arcs: usize,
    child_blocks: usize,
    unstyled: usize,
}

/// One drawn instance's oriented box, depth and stroke run: enough to lay
/// the same quad `shape_pass.wgsl`'s vertex stage draws, on the CPU.
#[derive(Clone, Copy)]
struct DrawnShapeQuad {
    oriented: shape_bake::OrientedBox,
    depth: f64,
    stroke_run: (u32, u32),
}

/// The world-space box `quad`'s four corners cover.
fn quad_bounds(quad: &[DVec2; 4]) -> (DVec2, DVec2) {
    quad.iter().fold(
        (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY)),
        |(min, max), &corner| (min.min(corner), max.max(corner)),
    )
}

/// The world-space box a shape's data ring covers.
fn ring_bounds(ring: &[[f64; 2]]) -> (DVec2, DVec2) {
    ring.iter().fold(
        (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY)),
        |(min, max), &[x, y]| {
            let point = DVec2::new(x, y);
            (min.min(point), max.max(point))
        },
    )
}

/// Whether a world box overlaps the ground the camera last covered. Before
/// any frame there is no ground to test against and everything is on screen.
fn on_screen(view: Option<(DVec2, DVec2)>, (min, max): (DVec2, DVec2)) -> bool {
    let Some((view_min, view_max)) = view else {
        return true;
    };
    min.x <= view_max.x && max.x >= view_min.x && min.y <= view_max.y && max.y >= view_min.y
}

/// How far past the rim one style's ink can reach, mirroring the shader's
/// `outward_reach`: one screen pixel for the rim's own fade, plus the
/// widest outward stroke.
fn outward_reach(
    strokes: &[style_rows::StrokeRecord],
    run: (u32, u32),
    depth: f64,
    world_per_px: f64,
    world_per_m: f64,
) -> f64 {
    let mut reach = world_per_px;
    for stroke in &strokes[run.0 as usize..(run.0 + run.1) as usize] {
        let per_unit = if stroke.unit == style_rows::STROKE_UNIT_M {
            world_per_m
        } else {
            world_per_px
        };
        let half_width = stroke.width as f64 * 0.5 * per_unit;
        let centre = stroke.offset as f64 * depth;
        let outermost = if stroke.align == style_rows::STROKE_ALIGN_INSIDE {
            centre
        } else if stroke.align == style_rows::STROKE_ALIGN_OUTSIDE {
            centre - 2.0 * half_width
        } else {
            centre - half_width
        };
        reach = reach.max(world_per_px - outermost);
    }
    reach
}

/// Screen pixels the drawn quads cover this frame: each oriented box grown
/// by `outward_reach` as the vertex stage grows it, projected through
/// `camera`, clipped to the viewport. Overlap counts twice: these are the
/// pixels the fragment stage runs, not final coverage.
fn shape_quad_screen_px(
    shapes: &[DrawnShapeQuad],
    strokes: &[style_rows::StrokeRecord],
    reference: DVec2,
    camera: &Camera,
) -> usize {
    let world_per_px = 1.0 / camera.scale();
    let world_per_m = crate::camera::world_units_per_metre(world_y_to_lat(reference.y));
    let viewport = camera.viewport().size;
    let total: f64 = shapes
        .iter()
        .map(|shape| {
            let reach = outward_reach(
                strokes,
                shape.stroke_run,
                shape.depth,
                world_per_px,
                world_per_m,
            );
            let half = shape.oriented.half + DVec2::splat(reach);
            let across = shape.oriented.across();
            let centre = shape.oriented.centre + reference;
            let corners = [
                centre + shape.oriented.axis * half.x + across * half.y,
                centre - shape.oriented.axis * half.x + across * half.y,
                centre - shape.oriented.axis * half.x - across * half.y,
                centre + shape.oriented.axis * half.x - across * half.y,
            ];
            let Some(screen) = corners
                .iter()
                .map(|&corner| camera.world_to_screen(corner))
                .collect::<Option<Vec<DVec2>>>()
            else {
                return 0.0;
            };
            clipped_quad_px(&screen, viewport)
        })
        .sum();
    total.round() as usize
}

/// The area of convex polygon `corners`, clipped to the rectangle `[0,
/// viewport.x] x [0, viewport.y]` — the same edges a rasteriser discards
/// past.
fn clipped_quad_px(corners: &[DVec2], viewport: DVec2) -> f64 {
    let edges = [
        (DVec2::new(1.0, 0.0), 0.0),
        (DVec2::new(-1.0, 0.0), -viewport.x),
        (DVec2::new(0.0, 1.0), 0.0),
        (DVec2::new(0.0, -1.0), -viewport.y),
    ];
    let mut poly = corners.to_vec();
    for (normal, offset) in edges {
        if poly.is_empty() {
            break;
        }
        poly = clip_polygon_edge(&poly, normal, offset);
    }
    shoelace_area(&poly).abs()
}

/// One Sutherland-Hodgman clip step: `poly` cut to the half-plane where
/// `normal.dot(p) >= offset`.
fn clip_polygon_edge(poly: &[DVec2], normal: DVec2, offset: f64) -> Vec<DVec2> {
    let mut output = Vec::with_capacity(poly.len() + 1);
    for i in 0..poly.len() {
        let curr = poly[i];
        let prev = poly[(i + poly.len() - 1) % poly.len()];
        let curr_in = normal.dot(curr) >= offset;
        let prev_in = normal.dot(prev) >= offset;
        if curr_in {
            if !prev_in {
                output.push(edge_crossing(prev, curr, normal, offset));
            }
            output.push(curr);
        } else if prev_in {
            output.push(edge_crossing(prev, curr, normal, offset));
        }
    }
    output
}

/// Where segment `a`-`b` crosses the line `normal.dot(p) == offset`.
fn edge_crossing(a: DVec2, b: DVec2, normal: DVec2, offset: f64) -> DVec2 {
    let da = normal.dot(a) - offset;
    let db = normal.dot(b) - offset;
    a + (b - a) * (da / (da - db))
}

/// Signed area of the closed polygon `pts` (shoelace); 0 below 3 points.
fn shoelace_area(pts: &[DVec2]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        sum += a.x * b.y - b.x * a.y;
    }
    sum * 0.5
}

/// One `set_shapes` call's own cost and what the shape path is holding
/// afterwards: what a perf sink needs to tell a slow push apart from a full
/// atlas or a style table churning its rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShapePushStats {
    /// Shapes in the push, placed or not.
    pub shapes: usize,
    /// Bakes this push queued — the rest were retained or already queued.
    pub arrivals: usize,
    /// Worker time the bakes that landed since the previous push cost
    /// together, and the worst single one. Zero when nothing landed.
    pub build_total: Duration,
    pub build_max: Duration,
    /// Bytes written into the bake atlas since the previous push.
    pub upload_bytes: u64,
    /// What the atlas is holding once the push settles.
    pub atlas: shape_atlas::AtlasOccupancy,
    /// Landed bakes the atlas had no room for, since the previous push.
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
    /// Instances the pass draws — the drawn set, which may still be the
    /// previous push's while this one's shapes bake.
    pub instances: usize,
}

/// One `render`/`render_offscreen` call's stage breakdown — the input a
/// perf sink needs to split a slow frame into a cause, since the call's own
/// total (map-ffi's `map_render` dur_us) can't tell tile upload, pass
/// encoding, and present/poll apart. `Engine` doesn't log anywhere itself;
/// a caller reads `Engine::last_frame_timings`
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
    /// `encode_pass`'s "Tile Pass": checkerboard + mask pre-pass + every
    /// drawn tile's fill/line draws + band overlay — the basemap content, one
    /// wgpu pass for stencil-ownership reasons (see the module doc). The
    /// accuracy circle is in the shape pass.
    pub basemap_pass: Duration,
    /// `encode_pass`'s "Shape Pass": the shape draw, then the accuracy
    /// circle, which stays topmost.
    pub shape_pass: Duration,
    /// Screen pixels the shape pass's quads cover this frame, summed over
    /// every drawn instance's oriented box grown by its reach and clipped to
    /// the viewport. Overlap between quads counts twice: it is pixels the
    /// fragment stage runs, not final coverage.
    pub shape_quad_px: usize,
    /// Fields the field pass builds this frame — the reconcile's job list
    /// length.
    pub shape_field_jobs: usize,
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

            shape_atlas: pipelines.shape_atlas,
            shape_cache: shape_cache::ShapeCache::new(),
            style_rows: style_rows::StyleRows::new(pipelines.palette_srgb_target),
            style_row_texture: pipelines.style_row_texture,
            shape_pass_bgl: pipelines.shape_pass_bgl,
            shape_pass_pipeline: pipelines.shape_pass_pipeline,
            shape_pass_set: None,
            shape_field_layers: pipelines.shape_field_layers,
            shape_fields: shape_field::ShapeFields::new(),
            shape_field_bgl: pipelines.shape_field_bgl,
            shape_field_pipeline: pipelines.shape_field_pipeline,
            shape_field_shapes: Vec::new(),
            shape_quad_shapes: Vec::new(),
            shape_fields_stale: false,
            shape_bake: Box::new(shape_bake_pool::ShapeBakePool::new(
                shape_bake_pool::bake_thread_count(),
            )),
            wanted: Vec::new(),
            drawn: Vec::new(),
            wanted_generation: 0,
            drawn_generation: 0,
            shape_rows: ShapeStyleRows::default(),
            draw_set: DrawSetStats::default(),
            shape_upload_bytes: 0,
            ground_bounds: None,
            last_shapes: Vec::new(),
            last_stacks: Vec::new(),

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

    /// Replaces the wanted shape set, queues a bake for every shape not held
    /// or already queued, and returns at once; the previous set keeps drawing
    /// until this one's on-screen shapes have landed. An empty slice clears
    /// everything. Returns the push's cost for a perf sink.
    pub fn set_shapes(&mut self, shapes: &[Shape], stacks: &[StyleStack]) -> ShapePushStats {
        self.last_shapes = shapes.to_vec();
        self.last_stacks = stacks.to_vec();

        let geometry: Vec<ShapeGeometry> =
            shapes.iter().map(|shape| shape.geometry.clone()).collect();
        let keys: Vec<shape_cache::ShapeKey> = geometry.iter().map(Into::into).collect();
        self.wanted = shapes
            .iter()
            .zip(&keys)
            .map(|(shape, key)| {
                let (ring_min, ring_max) = ring_bounds(&shape.geometry.ring);
                WantedShape {
                    key: key.clone(),
                    style: shape.style,
                    opacity: shape.opacity,
                    ring_min,
                    ring_max,
                }
            })
            .collect();
        self.wanted_generation += 1;

        // On-screen shapes queue first, so the flip waits on the shortest
        // possible run of bakes.
        let view = self.ground_bounds;
        let on_screen_flags: Vec<bool> = self
            .wanted
            .iter()
            .map(|shape| on_screen(view, (shape.ring_min, shape.ring_max)))
            .collect();
        let jobs = self.shape_cache.reconcile(
            &geometry,
            &keys,
            &on_screen_flags,
            self.shape_atlas.allocator(),
        );
        let arrivals = jobs.len();
        self.shape_bake
            .set_wanted(self.shape_cache.wanted_in_flight_keys());
        for job in jobs {
            self.shape_bake.request(job);
        }

        // Any stack a wanted shape references earns a row: its shapes may
        // not be built yet, and the row has to be there when they are.
        let mut used = vec![false; stacks.len()];
        for shape in shapes {
            if let Some(slot) = used.get_mut(shape.style as usize) {
                *slot = true;
            }
        }
        let mut rows = self.style_rows.reconcile(stacks, &used);
        for (row, texels) in &rows.uploads {
            self.style_row_texture.upload(&self.queue, *row, texels);
        }
        self.shape_rows = ShapeStyleRows {
            row_of: std::mem::take(&mut rows.row_of),
            stroke_run: std::mem::take(&mut rows.stroke_run),
            strokes: std::mem::take(&mut rows.strokes),
        };

        self.flip_if_landed();
        self.rebuild_draw_set();

        let build = self.shape_cache.take_build();
        ShapePushStats {
            shapes: shapes.len(),
            arrivals,
            build_total: build.total,
            build_max: build.max,
            upload_bytes: std::mem::take(&mut self.shape_upload_bytes),
            atlas: self.shape_atlas.occupancy(),
            unplaced: self.shape_cache.take_unplaced(),
            retained: self.shape_cache.stats(),
            child_blocks: self.draw_set.child_blocks,
            arcs: self.draw_set.arcs,
            rows_baked: rows.uploads.len(),
            rows_in_use: rows.rows_in_use,
            row_bake: rows.bake,
            unstyled: self.draw_set.unstyled + rows.over_cap,
            strokes: self.shape_rows.strokes.len(),
            strokes_dropped: rows.strokes_dropped,
            fills_dropped: rows.fills_dropped,
            instances: self.draw_set.instances,
        }
    }

    /// The world box a wanted shape covers: its bake's own once the shape is
    /// held, otherwise its ring's.
    fn shape_bounds(&self, shape: &WantedShape) -> (DVec2, DVec2) {
        match self.shape_cache.get(&shape.key) {
            Some(cached) => {
                let reference = self.shape_cache.reference();
                (cached.bbox_min + reference, cached.bbox_max + reference)
            }
            None => (shape.ring_min, shape.ring_max),
        }
    }

    /// Makes the wanted set the drawn one, once every wanted shape the
    /// camera can see has landed — held, done with no ink, or unplaceable.
    /// Until then the previous drawn set stays on screen. Returns whether
    /// the drawn set changed.
    fn flip_if_landed(&mut self) -> bool {
        if self.drawn_generation == self.wanted_generation {
            return false;
        }
        let view = self.ground_bounds;
        let waiting = self.wanted.iter().any(|shape| {
            self.shape_cache.is_in_flight(&shape.key) && on_screen(view, self.shape_bounds(shape))
        });
        if waiting {
            return false;
        }
        self.drawn = self.wanted.clone();
        self.drawn_generation = self.wanted_generation;
        true
    }

    /// Rebuilds the shape pass's resources from the drawn set: one instance
    /// per placed shape with a style row, the arcs those instances read, and
    /// the live strokes. `None` where the set draws nothing.
    fn rebuild_draw_set(&mut self) {
        let mut instances = Vec::with_capacity(self.drawn.len());
        let mut field_shapes = Vec::with_capacity(self.drawn.len());
        let mut quad_shapes = Vec::with_capacity(self.drawn.len());
        let mut arcs: Vec<shape_bake::BakeArc> = Vec::new();
        let mut child_blocks = 0usize;
        let mut unstyled = 0usize;
        let reference = self.shape_cache.reference();
        for shape in &self.drawn {
            let Some(cached) = self.shape_cache.get(&shape.key) else {
                continue;
            };
            let Some(row) = self
                .shape_rows
                .row_of
                .get(shape.style as usize)
                .copied()
                .flatten()
            else {
                unstyled += 1;
                continue;
            };
            let arc_base = arcs.len() as u32;
            arcs.extend_from_slice(&cached.grid.arcs);
            // The strip's own width names the child count directly — the
            // grid's child blocks are released once uploaded, so this reads
            // off the placement instead.
            child_blocks += cached.strip.map_or(0, |strip| (strip.width / 2) as usize);
            instances.push(shape_pass::ShapeInstance::new(
                cached,
                arc_base,
                row,
                self.shape_rows.stroke_run[shape.style as usize],
                shape.opacity,
            ));
            field_shapes.push(shape_field::FieldShape {
                key: shape.key.clone(),
                half: cached.oriented.half,
                bounds: (cached.bbox_min + reference, cached.bbox_max + reference),
            });
            quad_shapes.push(DrawnShapeQuad {
                oriented: cached.oriented,
                depth: cached.depth,
                stroke_run: self.shape_rows.stroke_run[shape.style as usize],
            });
        }
        self.draw_set = DrawSetStats {
            instances: instances.len(),
            arcs: arcs.len(),
            child_blocks,
            unstyled,
        };
        self.shape_field_shapes = field_shapes;
        self.shape_quad_shapes = quad_shapes;
        self.shape_fields_stale = true;
        self.shape_pass_set = (!instances.is_empty()).then(|| {
            shape_pass::upload_set(
                &self.device,
                &self.shape_pass_bindings(),
                instances,
                arcs,
                self.shape_rows.strokes.clone(),
            )
        });
    }

    /// The textures and layouts the pass's bind groups are built against.
    fn shape_pass_bindings(&self) -> shape_pass::ShapePassBindings<'_> {
        shape_pass::ShapePassBindings {
            layout: &self.shape_pass_bgl,
            field_layout: &self.shape_field_bgl,
            bake_atlas: &self.shape_atlas.view,
            rows: &self.style_row_texture.view,
            sampler: &self.style_row_texture.sampler,
            field_layers: &self.shape_field_layers.view,
        }
    }

    /// Brings the field cache in line with the shapes this camera can see: a
    /// layer for every drawn shape the view reaches, sized from this frame's
    /// scale, and the freed layers of every shape that left either. Hands the
    /// pass the records and the build list.
    fn reconcile_shape_fields(&mut self, camera: &Camera) -> usize {
        let view = Some(quad_bounds(&camera.visible_ground_quad()));
        let outcome = self
            .shape_fields
            .reconcile(&self.shape_field_shapes, view, camera.scale());
        let jobs = outcome.jobs.len();
        let Some(mut set) = self.shape_pass_set.take() else {
            self.shape_fields_stale = false;
            return jobs;
        };
        if self.shape_fields_stale || outcome.changed || set.field_jobs != outcome.jobs {
            set.set_fields(
                &self.device,
                &self.shape_pass_bindings(),
                &outcome.records,
                &outcome.jobs,
            );
        }
        self.shape_fields_stale = false;
        self.shape_pass_set = Some(set);
        jobs
    }

    /// Places every bake the pool has finished, uploads what they produced,
    /// and flips the drawn set once the wanted one is ready. A shape that
    /// lands after the flip joins the drawn set on its own frame.
    fn land_shape_bakes(&mut self) {
        let generation = self.shape_bake.generation();
        let done: Vec<shape_bake_pool::BakeDone> = self
            .shape_bake
            .drain_completed()
            .into_iter()
            .filter(|finished| finished.generation == generation)
            .collect();
        let landing = self.shape_cache.land(done, self.shape_atlas.allocator());
        for job in landing.requeued {
            self.shape_bake.request(job);
        }

        for (region, strip, grid) in self.shape_cache.pending_uploads() {
            self.shape_atlas.upload(&self.queue, &region, grid);
            if let Some(strip) = strip {
                self.shape_atlas.upload_children(&self.queue, &strip, grid);
            }
            self.shape_upload_bytes += shape_atlas::upload_bytes(grid, strip.is_some());
        }
        self.shape_cache.clear_pending();

        let flipped = self.flip_if_landed();
        let landed: HashSet<&shape_cache::ShapeKey> = landing.landed.iter().collect();
        if flipped || self.drawn.iter().any(|shape| landed.contains(&shape.key)) {
            self.rebuild_draw_set();
        }
    }

    /// Whether the shape path still owes the drawn set something: a queued
    /// bake the latest push wants, or a wanted set not yet flipped in.
    fn shapes_loading(&self) -> bool {
        self.shape_cache.wanted_in_flight() || self.drawn_generation != self.wanted_generation
    }

    /// Swaps the thread pool for one a test runs by hand, and hands back the
    /// handle it drives.
    #[cfg(test)]
    fn use_inline_bake_pool(&mut self) -> std::sync::Arc<shape_bake_pool::InlineBakePool> {
        let pool = shape_bake_pool::InlineBakePool::new();
        self.shape_bake = Box::new(std::sync::Arc::clone(&pool));
        pool
    }

    /// Runs every queued bake and frames until the wanted set is drawn.
    #[cfg(test)]
    fn settle_shapes(
        &mut self,
        pool: &std::sync::Arc<shape_bake_pool::InlineBakePool>,
        camera: &Camera,
    ) {
        for _ in 0..8 {
            pool.complete_all();
            self.prepare_frame(camera);
            if !self.shapes_loading() {
                return;
            }
        }
        panic!("the shape set never settled");
    }

    /// Last `set_shapes` call's shapes and stacks. A rejected push never
    /// reaches the engine, so these always describe what is on screen.
    /// Dev/diagnostic surface, no API stability guarantee.
    pub fn shapes(&self) -> (&[Shape], &[StyleStack]) {
        (&self.last_shapes, &self.last_stacks)
    }

    /// Dev dial: sets the texel count every shape bakes at, drops every
    /// retained bake, retires every queued one, and re-pushes the last
    /// `set_shapes` call at the new count. With nothing pushed it just
    /// stores the count.
    pub fn set_bake_texels_across(&mut self, texels_across: u32) -> ShapePushStats {
        self.shape_bake.cancel_all();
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

    /// Content activity as of the last `prepare_frame`: tile loads and
    /// queued shape bakes together.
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
            self.gpu_timing = Some(GpuTiming::new(&self.device, &self.queue));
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

        self.ground_bounds = Some(quad_bounds(&camera.visible_ground_quad()));
        self.land_shape_bakes();
        let shape_field_jobs = self.reconcile_shape_fields(camera);
        self.last_frame_timings.shape_quad_px = shape_quad_screen_px(
            &self.shape_quad_shapes,
            &self.shape_rows.strokes,
            self.shape_cache.reference(),
            camera,
        );
        self.last_frame_timings.shape_field_jobs = shape_field_jobs;
        // Shapes keep the caller ticking on the same terms tiles do: there is
        // more of this frame's content still to come.
        if self.shapes_loading() {
            self.content_activity = Activity::Loading;
        }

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
                        beginning_of_pass_write_index: Some(q.strength_begin()),
                        end_of_pass_write_index: Some(q.strength_end()),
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
        // The field builds are shape work, so they sit inside the shape span:
        // the field pass opens it and the shape pass closes it.
        let field_timestamp = queries
            .zip(self.gpu_timing.as_ref())
            .map(|(q, t)| (t.query_set(), q.shape_begin()));
        let field_ran = self.encode_field_pass(&mut encoder, camera, field_timestamp);
        if field_ran {
            self.shape_fields.mark_built();
        }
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
                        beginning_of_pass_write_index: (!field_ran).then(|| q.shape_begin()),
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
            // and every shape, so it never sits under them. Fill then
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
        }
        self.last_frame_timings.shape_pass = shape_start.elapsed();
        encoder.finish()
    }

    /// Draws every field the reconcile asked for, one pass per field onto its
    /// own layer. The first of them opens the shape span. `false` where
    /// nothing was waiting, in which case no pass is encoded at all.
    fn encode_field_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        timestamp: Option<(&wgpu::QuerySet, u32)>,
    ) -> bool {
        let Some(set) = &self.shape_pass_set else {
            return false;
        };
        if set.field_jobs.is_empty() {
            return false;
        }

        let immediate = self.shape_immediate(camera);
        for (slot, job) in set.field_jobs.iter().enumerate() {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Shape Field Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.shape_field_layers.layers[job.layer as usize],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timestamp.filter(|_| slot == 0).map(|(query_set, begin)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(begin),
                        end_of_pass_write_index: None,
                    }
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.shape_field_pipeline);
            pass.set_bind_group(0, Some(&set.field_bind_group), &[]);
            pass.set_immediates(0, bytemuck::bytes_of(&immediate));
            pass.set_vertex_buffer(0, self.unit_quad_vertex_buffer.slice(..));
            pass.set_index_buffer(
                self.unit_quad_index_buffer.slice(..),
                wgpu::IndexFormat::Uint32,
            );
            let slot = slot as u32;
            pass.draw_indexed(0..UNIT_QUAD_INDICES.len() as u32, 0, slot..slot + 1);
        }
        true
    }

    /// Renders the current shape set through the pass's readback entry point
    /// and hands back every pixel of a `size`x`size` float target: the
    /// shader's own normalised depth in R, the reference-relative world
    /// position it measured in GB, and 1 in A wherever an instance covered
    /// the pixel. The acceptance check's window onto the real shader.
    #[cfg(test)]
    fn read_shape_depth(&mut self, camera: &Camera, size: u32) -> Vec<[f32; 4]> {
        const FORMAT: TextureFormat = TextureFormat::Rgba32Float;
        let pipeline = shape_pass::build_depth_pipeline(&self.device, &self.shape_pass_bgl, FORMAT);
        let bytes = self.read_shape_target(camera, size, &pipeline, FORMAT, 16, false);
        bytemuck::cast_slice::<u8, f32>(&bytes)
            .chunks_exact(4)
            .map(|px| [px[0], px[1], px[2], px[3]])
            .collect()
    }

    /// Renders the current shape set through the real, blended `fs_main`
    /// pipeline over a transparent `size`x`size` target and hands back every
    /// pixel: the premultiplied colour the pass actually draws.
    #[cfg(test)]
    fn read_shape_color(&mut self, camera: &Camera, size: u32) -> Vec<[f32; 4]> {
        const FORMAT: TextureFormat = TextureFormat::Rgba16Float;
        let pipeline = shape_pass::build_pipeline(&self.device, &self.shape_pass_bgl, FORMAT);
        let bytes = self.read_shape_target(camera, size, &pipeline, FORMAT, 8, true);
        bytemuck::cast_slice::<u8, u16>(&bytes)
            .chunks_exact(4)
            .map(|px| [px[0], px[1], px[2], px[3]].map(|bits| half::f16::from_bits(bits).to_f32()))
            .collect()
    }

    /// One shape draw through `pipeline` onto a fresh `size`x`size` target of
    /// `format`, fields built first, read back as raw bytes. `with_stencil`
    /// attaches the engine's stencil for a pipeline whose state expects one.
    #[cfg(test)]
    fn read_shape_target(
        &mut self,
        camera: &Camera,
        size: u32,
        pipeline: &RenderPipeline,
        format: TextureFormat,
        bytes_per_texel: u32,
        with_stencil: bool,
    ) -> Vec<u8> {
        let bytes_per_row = size * bytes_per_texel;

        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some("Shape Readback Target"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shape Readback Buffer"),
            size: (bytes_per_row * size) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&Default::default());
        if self.encode_field_pass(&mut encoder, camera, None) {
            self.shape_fields.mark_built();
        }
        {
            let stencil = with_stencil.then_some(RenderPassDepthStencilAttachment {
                view: &self.stencil_view,
                depth_ops: None,
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            });
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Shape Readback Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: stencil,
                ..Default::default()
            });
            if let Some(set) = &self.shape_pass_set {
                pass.set_pipeline(pipeline);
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
        let bytes = readback
            .slice(..)
            .get_mapped_range()
            .expect("mapped")
            .to_vec();
        readback.unmap();
        bytes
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
    fn set_shapes_retains_unchanged_shapes_and_holds_departed_ones() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let camera = test_camera();
        let stacks = vec![demo_stack()];
        let a = square_shape(0.5, 0.5, 1e-4, 0);
        let b = square_shape(0.5006, 0.5, 1e-4, 0);

        let first = engine.set_shapes(&[a.clone(), b.clone()], &stacks);
        assert_eq!(first.shapes, 2);
        assert_eq!(first.arrivals, 2, "both shapes are new");
        assert_eq!(first.instances, 0, "nothing draws until they land");
        assert_eq!(first.rows_baked, 1, "one stack, one row");
        assert_eq!(first.rows_in_use, 1);
        engine.settle_shapes(&pool, &camera);

        let landed = engine.set_shapes(&[a.clone(), b.clone()], &stacks);
        assert_eq!(landed.arrivals, 0, "nothing was re-traced or re-baked");
        assert_eq!(landed.instances, 2, "both are drawn now");
        assert!(landed.upload_bytes > 0 && landed.atlas.regions > 0);

        let again = engine.set_shapes(&[a.clone(), b.clone()], &stacks);
        assert_eq!(again.arrivals, 0);
        assert_eq!(again.upload_bytes, 0, "and nothing was re-uploaded");
        assert_eq!(again.rows_baked, 0, "nor the row rebaked");
        assert_eq!(again.atlas, landed.atlas, "the atlas is holding the same");

        let departed = engine.set_shapes(std::slice::from_ref(&a), &stacks);
        assert_eq!(departed.instances, 1, "b is no longer drawn");
        assert_eq!(
            departed.atlas, landed.atlas,
            "b's regions stay held, not freed"
        );

        let returned = engine.set_shapes(&[a.clone(), b.clone()], &stacks);
        assert_eq!(returned.arrivals, 0, "b costs nothing on return");
        assert_eq!(returned.upload_bytes, 0);
        assert_eq!(returned.instances, 2);

        let cleared = engine.set_shapes(&[], &stacks);
        assert_eq!(cleared.instances, 0);
        assert_eq!(cleared.atlas.regions, 0, "an empty push frees everything");
        assert_eq!(cleared.rows_in_use, 0, "and every style row with it");
        assert!(engine.shape_pass_set.is_none());
    }

    #[test]
    fn set_shapes_releases_a_placed_entrys_cpu_build_once_uploaded() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let stacks = vec![demo_stack()];
        let a = square_shape(0.5, 0.5, 1e-4, 0);

        engine.set_shapes(std::slice::from_ref(&a), &stacks);
        engine.settle_shapes(&pool, &test_camera());
        let key = shape_cache::ShapeKey::from(&a.geometry);
        let cached = engine.shape_cache.get(&key).expect("a is retained");

        assert!(
            cached.released,
            "the CPU-only build data was released once queued for upload"
        );
        assert!(!cached.grid.arcs.is_empty(), "the arc table stays");
        assert!(
            cached.grid.width > 0 && cached.grid.height > 0,
            "grid dims stay"
        );
        assert!(cached.depth > 0.0, "the depth stays");
        assert!(
            cached.region.width > 0 && cached.region.height > 0,
            "the placement stays"
        );
    }

    #[test]
    fn set_bake_texels_across_rebakes_the_last_push_at_the_new_count() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let camera = test_camera();
        let stacks = vec![demo_stack()];
        let shapes = vec![
            square_shape(0.5, 0.5, 1e-4, 0),
            square_shape(0.5006, 0.5, 1e-4, 0),
        ];
        engine.set_shapes(&shapes, &stacks);
        engine.settle_shapes(&pool, &camera);
        let first = engine.set_shapes(&shapes, &stacks);
        assert_eq!(first.instances, 2);
        let old_grid_texels = first.retained.grid_texels;

        let new_count = engine.bake_texels_across() * 2;
        let stats = engine.set_bake_texels_across(new_count);
        assert_eq!(engine.bake_texels_across(), new_count);
        assert_eq!(stats.arrivals, 2, "every retained shape re-queues");
        assert_eq!(stats.instances, 0, "and nothing draws until they land");

        engine.settle_shapes(&pool, &camera);
        let rebaked = engine.set_shapes(&shapes, &stacks);
        assert_eq!(
            rebaked.instances, 2,
            "the last push re-instances at the new count"
        );
        assert_ne!(
            rebaked.retained.grid_texels, old_grid_texels,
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
        let pool = engine.use_inline_bake_pool();
        let shapes = vec![
            square_shape(0.5, 0.5, 1e-4, 0),
            square_shape(0.5006, 0.5, 1e-4, 7),
        ];

        // Style 7 does not exist in a one-entry table.
        engine.set_shapes(&shapes, &[demo_stack()]);
        engine.settle_shapes(&pool, &test_camera());
        let stats = engine.set_shapes(&shapes, &[demo_stack()]);
        assert_eq!(stats.shapes, 2);
        assert_eq!(stats.instances, 1);
        assert_eq!(stats.unstyled, 1);
    }

    fn key_of(shape: &Shape) -> shape_cache::ShapeKey {
        shape_cache::ShapeKey::from(&shape.geometry)
    }

    /// The keys the drawn set is drawing, in paint order.
    fn drawn_keys(engine: &Engine) -> Vec<shape_cache::ShapeKey> {
        engine.drawn.iter().map(|shape| shape.key.clone()).collect()
    }

    #[test]
    fn a_push_queues_its_new_shapes_and_bakes_none_of_them() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let shapes = vec![
            square_shape(0.5, 0.5, 1e-4, 0),
            square_shape(0.5006, 0.5, 1e-4, 0),
        ];

        let stats = engine.set_shapes(&shapes, &[demo_stack()]);
        assert_eq!(stats.arrivals, shapes.len(), "every shape was queued");
        assert_eq!(stats.build_total, Duration::ZERO, "no bake has run");
        assert_eq!(stats.retained.shapes, 0, "the cache holds nothing new");
        assert_eq!(stats.instances, 0, "and nothing is drawn");
        assert_eq!(pool.queued(), shapes.len(), "all of it is in flight");
    }

    #[test]
    fn completing_every_job_lands_what_a_bake_on_the_spot_would_have() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let shapes = vec![
            square_shape(0.5, 0.5, 1e-4, 0),
            square_shape(0.5006, 0.5, 1e-4, 0),
        ];
        engine.set_shapes(&shapes, &[demo_stack()]);
        engine.settle_shapes(&pool, &test_camera());
        let stats = engine.set_shapes(&shapes, &[demo_stack()]);

        // The same geometry through the cache alone, every bake run as the
        // job is queued.
        let mut allocator = shape_atlas::AtlasAllocator::new();
        let mut cache = shape_cache::ShapeCache::new();
        let geometry: Vec<ShapeGeometry> =
            shapes.iter().map(|shape| shape.geometry.clone()).collect();
        cache.settle(&geometry, &mut allocator);

        assert_eq!(stats.instances, shapes.len());
        assert_eq!(stats.retained, cache.stats(), "the same bakes are held");
        assert_eq!(
            stats.atlas,
            allocator.occupancy(),
            "occupying the atlas the same way"
        );
    }

    #[test]
    fn the_flip_waits_for_the_on_screen_shapes_and_no_others() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let camera = test_camera();
        let stacks = vec![demo_stack()];
        let (view_min, view_max) = quad_bounds(&camera.visible_ground_quad());
        let span = (view_max - view_min).x;

        let first = square_shape(0.5, 0.5, span * 0.2, 0);
        let inside = square_shape(0.5, 0.5, span * 0.1, 0);
        let outside = square_shape(0.5 + span * 4.0, 0.5, span * 0.1, 0);
        engine.set_shapes(std::slice::from_ref(&first), &stacks);
        engine.settle_shapes(&pool, &camera);
        assert_eq!(drawn_keys(&engine), vec![key_of(&first)]);

        engine.set_shapes(&[inside.clone(), outside.clone()], &stacks);
        assert_eq!(pool.queued(), 2);
        // On-screen shapes queue first, so this runs `inside`'s bake alone.
        assert!(pool.complete_next());
        engine.prepare_frame(&camera);
        assert_eq!(
            drawn_keys(&engine),
            vec![key_of(&inside), key_of(&outside)],
            "the off-screen shape does not hold the flip up"
        );
        assert_eq!(engine.draw_set.instances, 1, "only `inside` is built");
        assert_eq!(
            engine.content_activity(),
            Activity::Loading,
            "the off-screen shape is still coming"
        );

        pool.complete_all();
        engine.prepare_frame(&camera);
        assert_eq!(engine.draw_set.instances, 2, "it joins on its own frame");
        assert_eq!(engine.content_activity(), Activity::Settled);
    }

    #[test]
    fn the_previous_drawn_set_stays_on_screen_while_the_next_one_bakes() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let camera = test_camera();
        let stacks = vec![demo_stack()];
        // Both cover the camera's ground, so B's bake is one the flip waits on.
        let a = square_shape(0.5, 0.5, 1e-4, 0);
        let b = square_shape(0.5, 0.5, 2e-4, 0);

        engine.set_shapes(std::slice::from_ref(&a), &stacks);
        engine.settle_shapes(&pool, &camera);

        engine.set_shapes(std::slice::from_ref(&b), &stacks);
        engine.prepare_frame(&camera);
        assert_eq!(drawn_keys(&engine), vec![key_of(&a)], "A is still drawn");
        assert_eq!(engine.draw_set.instances, 1);

        engine.settle_shapes(&pool, &camera);
        assert_eq!(drawn_keys(&engine), vec![key_of(&b)]);
    }

    #[test]
    fn a_shape_dropped_before_its_bake_ran_is_never_inserted() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let camera = test_camera();
        let stacks = vec![demo_stack()];
        let a = square_shape(0.5, 0.5, 1e-4, 0);
        let b = square_shape(0.5006, 0.5, 1e-4, 0);

        engine.set_shapes(&[a.clone(), b.clone()], &stacks);
        engine.set_shapes(std::slice::from_ref(&a), &stacks);
        engine.settle_shapes(&pool, &camera);

        assert!(engine.shape_cache.get(&key_of(&a)).is_some());
        assert!(
            engine.shape_cache.get(&key_of(&b)).is_none(),
            "b was dropped before its bake ran"
        );
        assert_eq!(engine.draw_set.instances, 1);
        assert!(!engine.shapes_loading(), "nothing is left in flight");
    }

    #[test]
    fn a_bake_that_lands_after_its_push_was_replaced_is_held_not_drawn() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let camera = test_camera();
        let stacks = vec![demo_stack()];
        let a = square_shape(0.5, 0.5, 1e-4, 0);
        let b = square_shape(0.5006, 0.5, 1e-4, 0);

        engine.set_shapes(std::slice::from_ref(&a), &stacks);
        engine.settle_shapes(&pool, &camera);
        let held = engine.set_shapes(std::slice::from_ref(&a), &stacks);

        // b's bake finishes, then the push that wanted it is replaced before
        // a frame can land the result.
        engine.set_shapes(&[a.clone(), b.clone()], &stacks);
        pool.complete_all();
        engine.set_shapes(std::slice::from_ref(&a), &stacks);
        engine.settle_shapes(&pool, &camera);

        let after = engine.set_shapes(std::slice::from_ref(&a), &stacks);
        assert!(
            engine.shape_cache.get(&key_of(&b)).is_some(),
            "b landed held, not dropped"
        );
        assert_eq!(
            after.atlas.regions,
            held.atlas.regions * 2,
            "b's own regions joined the atlas alongside a's"
        );
        assert_eq!(after.instances, 1, "b is held but not drawn");
        assert!(!drawn_keys(&engine).contains(&key_of(&b)));
        assert!(!engine.shapes_loading());

        let returned = engine.set_shapes(&[a.clone(), b.clone()], &stacks);
        assert_eq!(returned.arrivals, 0, "b costs nothing on return");
        assert_eq!(returned.instances, 2);
    }

    #[test]
    fn content_activity_stays_loading_until_the_on_screen_shapes_have_flipped() {
        let mut engine = pollster::block_on(Engine::new_offscreen(64, 64));
        let pool = engine.use_inline_bake_pool();
        let camera = test_camera();

        engine.prepare_frame(&camera);
        assert_eq!(engine.content_activity(), Activity::Settled);

        engine.set_shapes(&[square_shape(0.5, 0.5, 1e-4, 0)], &[demo_stack()]);
        engine.prepare_frame(&camera);
        assert_eq!(engine.content_activity(), Activity::Loading);

        pool.complete_all();
        engine.prepare_frame(&camera);
        assert_eq!(engine.content_activity(), Activity::Settled);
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

        // The accuracy circle draws in this pass too, so it encodes against
        // the same attachments.
        engine.set_location(Some(LocationPuck {
            world: DVec2::new(0.5, 0.5),
            radius_world: 1e-4,
            heading_deg: None,
        }));
        engine.set_location_visible(true);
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
        let pool = engine.use_inline_bake_pool();
        engine.set_shapes(
            &[square_shape(0.5, 0.5, 2e-4, 0)],
            std::slice::from_ref(&demo_stack()),
        );
        engine.toggle_checkerboard();
        engine.set_gpu_timing(true);

        let camera = test_camera();
        engine.settle_shapes(&pool, &camera);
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

        // A push replaces the set, so the next frames build fields: the span
        // then opens in the field pass and still has to be reported.
        engine.set_shapes(
            &[square_shape(0.45, 0.55, 3e-4, 0)],
            std::slice::from_ref(&demo_stack()),
        );
        engine.settle_shapes(&pool, &camera);
        let after: Vec<GpuPassTimings> = (0..16)
            .filter_map(|_| {
                engine.render_offscreen(&camera);
                engine.last_gpu_pass_timings()
            })
            .collect();
        assert!(
            after.iter().any(|t| t.shape_us.is_some()),
            "the field build's own span belongs to the shapes ({})",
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

    /// The rings the readback tests run over: the fit families and the square.
    fn readback_rings() -> Vec<(String, Vec<[f64; 2]>)> {
        let mut rings: Vec<(String, Vec<[f64; 2]>)> = shape_test_shapes::fits_rings()
            .into_iter()
            .map(|(name, ring)| (name.to_string(), ring))
            .collect();
        rings.push(("square".into(), shape_test_shapes::square_ring(1.0)));
        rings
    }

    /// A readback camera at `zoom`, square on the map's middle.
    fn readback_camera(zoom: f64) -> Camera {
        Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(READBACK_SIZE as f64, READBACK_SIZE as f64),
        )
    }

    /// The field as the shader samples it: the CPU read at the field's own
    /// texel centres, stored as halves, interpolated bilinearly. A field on
    /// the wrong frame or in the wrong region shows up here as drift.
    fn field_mirror(
        grid: &shape_bake::BakeGrid,
        oriented: &shape_bake::OrientedBox,
        record: &shape_field::FieldRecord,
        depth: f64,
        p: DVec2,
    ) -> f64 {
        let frame = record.frame();
        // The shader reads the box off the instance, in f32.
        let centre = oriented.centre.as_vec2().as_dvec2();
        let axis = oriented.axis.as_vec2().as_dvec2();
        let f = shape_field::texel_at(centre, axis, &frame, p) - DVec2::splat(0.5);
        let base = f.floor();
        let t = f - base;
        let mut value = 0.0;
        for (di, dj) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let weight =
                (di * t.x + (1.0 - di) * (1.0 - t.x)) * (dj * t.y + (1.0 - dj) * (1.0 - t.y));
            let q = shape_field::texel_centre(centre, axis, &frame, base.x + di, base.y + dj);
            let stored = shape_bake::candidate_distance(grid, q) / depth;
            value += weight * half::f16::from_f32(stored as f32).to_f64();
        }
        value
    }

    /// The acceptance check: the shader's own per-pixel depth against the
    /// exact distance to the shape it was baked from. Runs the real pass
    /// through a float target, so what is compared is what the draw computes.
    #[test]
    fn the_shaders_depth_matches_the_exact_distance_to_every_test_shape() {
        let mut engine = pollster::block_on(Engine::new_offscreen(READBACK_SIZE, READBACK_SIZE));
        let pool = engine.use_inline_bake_pool();
        let camera = readback_camera(READBACK_ZOOM);
        // The field is built once, at the first zoom, and read again half a
        // level in — root two magnified, and never rebuilt for it.
        let magnified = readback_camera(READBACK_ZOOM + 0.5);

        let families = readback_rings();
        let mut worst = Vec::new();
        for (name, ring) in families {
            for brush in shape_test_shapes::BRUSH_FRACTIONS {
                let geometry = readback_geometry(&ring, brush);
                engine.set_shapes(
                    &[Shape {
                        geometry: geometry.clone(),
                        style: 0,
                        opacity: 1.0,
                    }],
                    std::slice::from_ref(&demo_stack()),
                );
                engine.settle_shapes(&pool, &camera);
                assert_eq!(
                    engine.draw_set.instances, 1,
                    "{name} at brush {brush} must draw"
                );

                let reference = engine.shape_cache.reference();
                let cached = engine
                    .shape_cache
                    .get(&shape_cache::ShapeKey::from(&geometry))
                    .expect("the shape is retained");
                let (depth, origin, texel) = (cached.depth, cached.grid.origin, cached.grid.texel);
                let span = DVec2::new(cached.grid.width as f64, cached.grid.height as f64) * texel;
                let local = ShapeGeometry {
                    ring: geometry
                        .ring
                        .iter()
                        .map(|&[x, y]| [x - reference.x, y - reference.y])
                        .collect(),
                    ..geometry.clone()
                };
                let (pieces, elements) = shape_bake::resolve(&local);

                let grid = cached.grid.clone();
                let oriented = cached.oriented;
                let record = engine
                    .shape_fields
                    .record_of(&shape_cache::ShapeKey::from(&geometry))
                    .expect("the drawn shape holds a field");
                // The read's own hard bound, plus how far a bilinear sample
                // can sit from the nearest field texel centre it was built
                // from — both in world units, both over this shape's depth.
                let bound = (shape_bake::BAKE_CANDIDATE_ERROR_BOUND_TEXELS * texel
                    + 0.5 * 2f64.sqrt() * record.frame().texel)
                    / depth;

                for (view, label) in [(&camera, "at zoom"), (&magnified, "magnified")] {
                    let pixels = engine.read_shape_depth(view, READBACK_SIZE);
                    let mut error: f64 = 0.0;
                    let mut drift: f64 = 0.0;
                    let mut checked = 0usize;
                    for pixel in pixels {
                        if pixel[3] < 1.0 {
                            continue;
                        }
                        let p = DVec2::new(pixel[1] as f64, pixel[2] as f64);
                        // Only inside the grid: past it the read extrapolates
                        // a border texel's wall, which the bake promises
                        // nothing about.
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
                        let cpu = field_mirror(&grid, &oriented, &record, depth, p);
                        drift = drift.max((pixel[0] as f64 - cpu).abs());
                    }
                    assert!(
                        checked > 500,
                        "{name} at brush {brush} {label} covered too little"
                    );
                    worst.push((
                        format!("{name}@{brush} {label}"),
                        error,
                        drift,
                        checked,
                        bound,
                        (record.w, record.h),
                    ));
                }
            }
        }

        for (name, error, drift, checked, _, field) in &worst {
            println!(
                "readback {name}: worst {error:.5} of depth vs the shape, \
                 {drift:.5} vs the CPU read, over {checked} pixels, \
                 field {} x {}",
                field.0, field.1
            );
        }
        for (name, error, drift, _, bound, _) in &worst {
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

    /// The quad's one promise: every pixel within outward reach of the ink
    /// is rasterised, for each test shape and its turned copy. Uncovered
    /// pixels report no world position, so at bearing 0 and pitch 0 the
    /// camera's own inverse maps them.
    #[test]
    fn the_quad_covers_every_pixel_within_reach_of_every_test_shape() {
        let mut engine = pollster::block_on(Engine::new_offscreen(READBACK_SIZE, READBACK_SIZE));
        let pool = engine.use_inline_bake_pool();
        let camera = Camera::new(
            Pose {
                centre: DVec2::new(0.5, 0.5),
                zoom: READBACK_ZOOM,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(READBACK_SIZE as f64, READBACK_SIZE as f64),
        );

        let mut families = Vec::new();
        for (name, ring) in readback_rings() {
            let turned =
                shape_test_shapes::rotated_ring(&ring, shape_test_shapes::OFF_AXIS_DEGREES);
            families.push((name.clone(), ring));
            families.push((format!("{name} turned"), turned));
        }

        let world_per_px = 1.0 / camera.scale();
        let mut counts = Vec::new();
        for (name, ring) in families {
            for brush in shape_test_shapes::BRUSH_FRACTIONS {
                let geometry = readback_geometry(&ring, brush);
                engine.set_shapes(
                    &[Shape {
                        geometry: geometry.clone(),
                        style: 0,
                        opacity: 1.0,
                    }],
                    std::slice::from_ref(&demo_stack()),
                );
                engine.settle_shapes(&pool, &camera);
                assert_eq!(
                    engine.draw_set.instances, 1,
                    "{name} at brush {brush} must draw"
                );

                let reference = engine.shape_cache.reference();
                let cached = engine
                    .shape_cache
                    .get(&shape_cache::ShapeKey::from(&geometry))
                    .expect("the shape is retained");
                let (depth, bbox_min, bbox_max) = (cached.depth, cached.bbox_min, cached.bbox_max);
                let local = ShapeGeometry {
                    ring: geometry
                        .ring
                        .iter()
                        .map(|&[x, y]| [x - reference.x, y - reference.y])
                        .collect(),
                    ..geometry.clone()
                };
                let (pieces, elements) = shape_bake::resolve(&local);
                let reach = outward_reach(
                    &engine.shape_rows.strokes,
                    engine.shape_rows.stroke_run[0],
                    depth,
                    world_per_px,
                    crate::camera::world_units_per_metre(world_y_to_lat(reference.y)),
                );

                let pixels = engine.read_shape_depth(&camera, READBACK_SIZE);
                let (mut quad, mut axis_box, mut missed) = (0usize, 0usize, 0usize);
                for (index, pixel) in pixels.iter().enumerate() {
                    let screen = DVec2::new(
                        (index as u32 % READBACK_SIZE) as f64 + 0.5,
                        (index as u32 / READBACK_SIZE) as f64 + 0.5,
                    );
                    let p = camera.screen_to_world(screen.x, screen.y) - reference;
                    let rasterised = pixel[3] >= 1.0;
                    if rasterised {
                        quad += 1;
                        let reported = DVec2::new(pixel[1] as f64, pixel[2] as f64);
                        assert!(
                            reported.distance(p) <= world_per_px,
                            "{name} at brush {brush}: the pixel-to-world map puts {screen} at \
                             {p}, the shader at {reported}"
                        );
                    }
                    // Past the axis-aligned box by more than the reach, the
                    // ink is further still: nothing to paint there.
                    if p.cmplt(bbox_min - DVec2::splat(reach)).any()
                        || p.cmpgt(bbox_max + DVec2::splat(reach)).any()
                    {
                        continue;
                    }
                    axis_box += 1;
                    let distance = shape_bake::outline_distance(p, &elements);
                    let signed = if shape_bake::coverage(p, &pieces) > 0.0 {
                        distance
                    } else {
                        -distance
                    };
                    if signed > -reach && !rasterised {
                        missed += 1;
                    }
                }
                assert_eq!(
                    missed, 0,
                    "{name} at brush {brush}: {missed} pixels within reach of the ink went \
                     unrasterised"
                );
                counts.push((format!("{name}@{brush}"), quad, axis_box));
            }
        }

        for (name, quad, axis_box) in &counts {
            println!(
                "coverage {name}: the quad rasterised {quad} pixels, \
                 the axis-aligned box plus reach holds {axis_box}"
            );
        }
    }

    /// A square filling a known fraction of the viewport reports
    /// `shape_quad_px` within one pixel row of the box `outward_reach`
    /// grows it to, at this camera's scale.
    #[test]
    fn shape_quad_px_matches_a_square_shapes_grown_box_area() {
        let mut engine = pollster::block_on(Engine::new_offscreen(READBACK_SIZE, READBACK_SIZE));
        let pool = engine.use_inline_bake_pool();
        let camera = readback_camera(READBACK_ZOOM);
        let geometry = readback_geometry(
            &shape_test_shapes::square_ring(1.0),
            shape_test_shapes::BRUSH_FRACTIONS[0],
        );
        engine.set_shapes(
            &[Shape {
                geometry: geometry.clone(),
                style: 0,
                opacity: 1.0,
            }],
            std::slice::from_ref(&demo_stack()),
        );
        engine.settle_shapes(&pool, &camera);

        let reference = engine.shape_cache.reference();
        let cached = engine
            .shape_cache
            .get(&shape_cache::ShapeKey::from(&geometry))
            .expect("the shape is retained");
        let world_per_px = 1.0 / camera.scale();
        let world_per_m = crate::camera::world_units_per_metre(world_y_to_lat(reference.y));
        let reach = outward_reach(
            &engine.shape_rows.strokes,
            engine.shape_rows.stroke_run[0],
            cached.depth,
            world_per_px,
            world_per_m,
        );
        let width_px = 2.0 * (cached.oriented.half.x + reach) * camera.scale();
        let height_px = 2.0 * (cached.oriented.half.y + reach) * camera.scale();
        let expected = width_px * height_px;
        let tolerance = 2.0 * (width_px + height_px);

        let actual = engine.last_frame_timings().shape_quad_px as f64;
        assert!(
            (actual - expected).abs() <= tolerance,
            "shape_quad_px {actual} is more than one pixel row from the expected {expected}"
        );
    }

    /// A frame with nothing drawn reports zero quad pixels and zero field
    /// jobs.
    #[test]
    fn a_frame_with_nothing_drawn_reports_zero_quad_px_and_zero_field_jobs() {
        let mut engine = pollster::block_on(Engine::new_offscreen(READBACK_SIZE, READBACK_SIZE));
        let camera = readback_camera(READBACK_ZOOM);
        engine.prepare_frame(&camera);
        let timings = engine.last_frame_timings();
        assert_eq!(timings.shape_quad_px, 0);
        assert_eq!(timings.shape_field_jobs, 0);
    }

    /// `shape_field_jobs` is the same count a direct reconcile call reports,
    /// once the drawn set has settled and nothing else has run in between.
    #[test]
    fn shape_field_jobs_matches_the_reconciles_job_count() {
        let mut engine = pollster::block_on(Engine::new_offscreen(READBACK_SIZE, READBACK_SIZE));
        let pool = engine.use_inline_bake_pool();
        let camera = readback_camera(READBACK_ZOOM);
        let geometry = readback_geometry(
            &shape_test_shapes::square_ring(1.0),
            shape_test_shapes::BRUSH_FRACTIONS[0],
        );
        engine.set_shapes(
            &[Shape {
                geometry,
                style: 0,
                opacity: 1.0,
            }],
            std::slice::from_ref(&demo_stack()),
        );
        engine.settle_shapes(&pool, &camera);

        let reported = engine.last_frame_timings().shape_field_jobs;
        let rechecked = engine.reconcile_shape_fields(&camera);
        assert_eq!(reported, rechecked);
    }

    /// `shape_pass.wgsl`'s `stroke_band` on the CPU: the `(outermost,
    /// innermost)` signed distances one pixel-width stroke paints between.
    fn cpu_stroke_band(stroke: &Stroke, depth: f64, world_per_px: f64) -> (f64, f64) {
        let Length::Px(px) = stroke.width else {
            unreachable!("the band test's strokes are pixel widths")
        };
        let half_width = px as f64 * 0.5 * world_per_px;
        let centre = stroke.offset as f64 * depth;
        match stroke.align {
            StrokeAlign::Inside => (centre, centre + 2.0 * half_width),
            StrokeAlign::Outside => (centre - 2.0 * half_width, centre),
            StrokeAlign::Centre => (centre - half_width, centre + half_width),
        }
    }

    /// Two strokes over no fill: an outside-aligned white rim and a centred
    /// red ring at half depth, wide enough that a pixel can sit well inside
    /// either band.
    fn bands_only_stack() -> StyleStack {
        StyleStack {
            fills: Vec::new(),
            strokes: vec![
                Stroke {
                    offset: 0.0,
                    width: Length::Px(6.0),
                    rgba: [255, 255, 255, 255],
                    align: StrokeAlign::Outside,
                },
                Stroke {
                    offset: 0.5,
                    width: Length::Px(6.0),
                    rgba: [255, 0, 0, 255],
                    align: StrokeAlign::Centre,
                },
            ],
        }
    }

    /// Through the real blended pipeline, every pixel the exact geometry puts
    /// well inside a stroke's band carries that stroke's colour, and every
    /// pixel well outside both bands carries nothing: the strokes the vertex
    /// stage resolves land where the fragment stage expects them.
    #[test]
    fn the_strokes_paint_their_bands_and_nothing_else() {
        let mut engine = pollster::block_on(Engine::new_offscreen(READBACK_SIZE, READBACK_SIZE));
        let pool = engine.use_inline_bake_pool();
        let camera = readback_camera(READBACK_ZOOM);
        let world_per_px = 1.0 / camera.scale();
        let margin = 1.5 * world_per_px;
        let stack = bands_only_stack();

        let mut families = Vec::new();
        for (name, ring) in readback_rings() {
            let turned =
                shape_test_shapes::rotated_ring(&ring, shape_test_shapes::OFF_AXIS_DEGREES);
            families.push((name.clone(), ring));
            families.push((format!("{name} turned"), turned));
        }

        for (name, ring) in families {
            let geometry = readback_geometry(&ring, shape_test_shapes::BRUSH_FRACTIONS[1]);
            engine.set_shapes(
                &[Shape {
                    geometry: geometry.clone(),
                    style: 0,
                    opacity: 1.0,
                }],
                std::slice::from_ref(&stack),
            );
            engine.settle_shapes(&pool, &camera);
            assert_eq!(engine.draw_set.instances, 1, "{name} must draw");

            let reference = engine.shape_cache.reference();
            let depth = engine
                .shape_cache
                .get(&shape_cache::ShapeKey::from(&geometry))
                .expect("the shape is retained")
                .depth;
            let local = ShapeGeometry {
                ring: geometry
                    .ring
                    .iter()
                    .map(|&[x, y]| [x - reference.x, y - reference.y])
                    .collect(),
                ..geometry.clone()
            };
            let (pieces, elements) = shape_bake::resolve(&local);
            let rim = cpu_stroke_band(&stack.strokes[0], depth, world_per_px);
            let ring = cpu_stroke_band(&stack.strokes[1], depth, world_per_px);

            let pixels = engine.read_shape_color(&camera, READBACK_SIZE);
            let (mut in_rim, mut in_ring, mut blank) = (0usize, 0usize, 0usize);
            for (index, pixel) in pixels.iter().enumerate() {
                let screen = DVec2::new(
                    (index as u32 % READBACK_SIZE) as f64 + 0.5,
                    (index as u32 / READBACK_SIZE) as f64 + 0.5,
                );
                let p = camera.screen_to_world(screen.x, screen.y) - reference;
                let distance = shape_bake::outline_distance(p, &elements);
                let s = if shape_bake::coverage(p, &pieces) > 0.0 {
                    distance
                } else {
                    -distance
                };
                let alpha = pixel[3] as f64;
                let well_inside = |band: (f64, f64)| s > band.0 + margin && s < band.1 - margin;
                let well_outside = |band: (f64, f64)| s < band.0 - margin || s > band.1 + margin;
                if well_inside(rim) {
                    in_rim += 1;
                    assert!(
                        alpha > 0.99 && pixel[1] > 0.99,
                        "{name}: rim pixel at s={s:.3e} reads {pixel:?}"
                    );
                } else if well_inside(ring) {
                    in_ring += 1;
                    assert!(
                        alpha > 0.99 && pixel[0] > 0.99 && pixel[1] < 0.01,
                        "{name}: ring pixel at s={s:.3e} reads {pixel:?}"
                    );
                } else if well_outside(rim) && well_outside(ring) {
                    blank += 1;
                    assert!(
                        alpha < 1e-3,
                        "{name}: blank pixel at s={s:.3e} reads {pixel:?}"
                    );
                }
            }
            assert!(
                in_rim > 50 && in_ring > 50 && blank > 500,
                "{name}: rim {in_rim}, ring {in_ring}, blank {blank} — too few to judge"
            );
        }
    }
}

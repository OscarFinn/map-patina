//! Shape draw pass: one instanced quad per shape, drawn after the tile pass
//! into the same attachments. The fragment reads the shape's baked distance
//! field, colours it from its style row and lays the live strokes over it.
//! Per frame this encodes a single draw and nothing else.

use bytemuck::Zeroable;
use glam::{DMat4, DVec2, Mat4, dvec3};
use wgpu::util::DeviceExt;
use wgpu::{
    BindGroup, BindGroupLayout, Buffer, BufferUsages, ColorTargetState, Device, FragmentState,
    PipelineLayoutDescriptor, RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor,
    ShaderSource, TextureFormat, VertexState,
};

use crate::camera::Camera;

/// Placement transform for the shape pass: camera matrix x reference
/// translation — `strength_field::patina_transform`'s pattern, one shared
/// anchor for the whole shape set instead of one per shape.
fn shape_transform(camera: &Camera, anchor: DVec2) -> Mat4 {
    let translation = DMat4::from_translation(dvec3(anchor.x, anchor.y, 0.0));
    (camera.matrix() * translation).as_mat4()
}

use super::shape_bake::BakeArc;
use super::shape_cache::CachedShape;
use super::style_rows::StrokeRecord;

/// The pass's WGSL, kept as a constant so the tests can hold its mirrored
/// values against the Rust ones.
const SHAPE_PASS_SHADER: &str = include_str!("shape_pass.wgsl");

/// Placement and the two camera scales a live stroke width resolves against.
/// Layout must match `shape_pass.wgsl`'s `ShapeImmediate` exactly.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ShapeImmediate {
    transform: Mat4,
    world_per_px: f32,
    world_per_m: f32,
    pad: [f32; 2],
}

impl ShapeImmediate {
    /// This frame's block: the shape set's own anchor transform, the camera's
    /// world units per screen pixel, and world units per ground metre at the
    /// reference's latitude.
    pub fn new(camera: &Camera, reference: DVec2, world_per_m: f64) -> Self {
        Self {
            transform: shape_transform(camera, reference),
            world_per_px: (1.0 / camera.scale()) as f32,
            world_per_m: world_per_m as f32,
            pad: [0.0; 2],
        }
    }
}

/// One shape as the pass draws it, positions reference-relative. Flat
/// scalars, matching `shape_pass.wgsl`'s `ShapeInstance` byte for byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ShapeInstance {
    centre_x: f32,
    centre_y: f32,
    axis_x: f32,
    axis_y: f32,
    half_along: f32,
    half_across: f32,
    region_x: u32,
    region_y: u32,
    region_w: u32,
    region_h: u32,
    strip_x: u32,
    strip_y: u32,
    arc_base: u32,
    style_row: u32,
    origin_x: f32,
    origin_y: f32,
    texel: f32,
    depth: f32,
    stroke_base: u32,
    stroke_count: u32,
    opacity: f32,
    pad: f32,
}

impl ShapeInstance {
    /// One retained shape's record. `arc_base` is where this shape's arcs
    /// start in the shared table, `stroke_run` its `(base, count)` in the
    /// shared stroke buffer.
    pub fn new(
        cached: &CachedShape,
        arc_base: u32,
        style_row: u32,
        stroke_run: (u32, u32),
        opacity: f32,
    ) -> Self {
        let region = cached.region.placement();
        // A shape with no split texels never follows a strip pointer, so any
        // origin does; zero keeps the record honest about holding nothing.
        let (strip_x, strip_y) = cached.strip.map_or((0, 0), |strip| (strip.x, strip.y));
        Self {
            centre_x: cached.oriented.centre.x as f32,
            centre_y: cached.oriented.centre.y as f32,
            axis_x: cached.oriented.axis.x as f32,
            axis_y: cached.oriented.axis.y as f32,
            half_along: cached.oriented.half.x as f32,
            half_across: cached.oriented.half.y as f32,
            region_x: region.origin_x,
            region_y: region.origin_y,
            region_w: region.width,
            region_h: region.height,
            strip_x,
            strip_y,
            arc_base,
            style_row,
            origin_x: cached.grid.origin.x as f32,
            origin_y: cached.grid.origin.y as f32,
            texel: cached.grid.texel as f32,
            depth: cached.depth as f32,
            stroke_base: stroke_run.0,
            stroke_count: stroke_run.1,
            opacity,
            pad: 0.0,
        }
    }
}

/// One push's GPU-resident draw resources: the instance list in paint order,
/// the concatenated arc table and stroke buffer, and the bind group holding
/// them beside the bake atlas and the style rows.
pub(super) struct ShapePassSet {
    // Held only so the buffers outlive `bind_group`'s use each frame.
    #[allow(dead_code)]
    instance_buffer: Buffer,
    #[allow(dead_code)]
    arc_buffer: Buffer,
    #[allow(dead_code)]
    stroke_buffer: Buffer,
    pub bind_group: BindGroup,
    pub instance_count: u32,
}

/// Bind group layout: the bake atlas (integer loads, no sampler), the style
/// row texture with its filtering sampler, then the arc, stroke and instance
/// buffers. The vertex stage needs the instances to place its quad and the
/// strokes to know how far past the rim to grow it.
pub(super) fn bind_group_layout(device: &Device) -> BindGroupLayout {
    let storage = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let texture = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Shape Pass Bind Group Layout"),
        entries: &[
            texture(0, false),
            texture(1, true),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            storage(3, wgpu::ShaderStages::FRAGMENT),
            storage(4, wgpu::ShaderStages::VERTEX_FRAGMENT),
            storage(5, wgpu::ShaderStages::VERTEX_FRAGMENT),
        ],
    })
}

/// Uploads one push's instance, arc and stroke arrays and builds the bind
/// group around them and the two textures the shader reads.
#[allow(clippy::too_many_arguments)]
pub(super) fn upload_set(
    device: &Device,
    layout: &BindGroupLayout,
    atlas: &wgpu::TextureView,
    rows: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    instances: Vec<ShapeInstance>,
    mut arcs: Vec<BakeArc>,
    mut strokes: Vec<StrokeRecord>,
) -> ShapePassSet {
    let instance_count = instances.len() as u32;
    // A set whose shapes have no rounded corners carries no arcs, and one
    // whose styles are fills only no strokes — neither can be a zero-sized
    // buffer, so pad with one element the instances never index.
    if arcs.is_empty() {
        arcs.push(BakeArc::zeroed());
    }
    if strokes.is_empty() {
        strokes.push(StrokeRecord::zeroed());
    }

    let buffer = |label: &str, contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: BufferUsages::STORAGE,
        })
    };
    let instance_buffer = buffer("Shape Instance Buffer", bytemuck::cast_slice(&instances));
    let arc_buffer = buffer("Shape Arc Buffer", bytemuck::cast_slice(&arcs));
    let stroke_buffer = buffer("Shape Stroke Buffer", bytemuck::cast_slice(&strokes));

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Shape Pass Bind Group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(atlas),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(rows),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: arc_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: stroke_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: instance_buffer.as_entire_binding(),
            },
        ],
    });

    ShapePassSet {
        instance_buffer,
        arc_buffer,
        stroke_buffer,
        bind_group,
        instance_count,
    }
}

/// Builds the shape pass's pipeline: premultiplied source-over onto the
/// colour target, blind to tile ownership, sharing the tile pass's stencil
/// attachment so both can be drawn against the same views.
pub(super) fn build_pipeline(
    device: &Device,
    layout: &BindGroupLayout,
    color_format: TextureFormat,
) -> RenderPipeline {
    build_pipeline_with(device, layout, color_format, "fs_main", true)
}

/// The pipeline shared by the real pass and the readback entry point, which
/// writes raw depth into a float target instead of colour.
fn build_pipeline_with(
    device: &Device,
    layout: &BindGroupLayout,
    color_format: TextureFormat,
    fragment_entry: &str,
    blended: bool,
) -> RenderPipeline {
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("Shape Pass Shader"),
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(SHAPE_PASS_SHADER)),
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Shape Pass Pipeline"),
        layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Shape Pass Pipeline Layout"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: super::BAND_OVERLAY_IMMEDIATE_BYTES,
        })),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<[f32; 2]>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                }],
            })],
            compilation_options: Default::default(),
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some(fragment_entry),
            targets: &[Some(ColorTargetState {
                format: color_format,
                blend: blended.then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        multisample: wgpu::MultisampleState::default(),
        depth_stencil: blended.then(super::stencil_ignorant),
        cache: None,
        multiview_mask: None,
    })
}

/// The readback pipeline: the same vertex stage into a float target whose
/// pixels carry the shader's own normalised depth and the world position it
/// measured. Test tool, so the acceptance check reads exactly what the pass
/// computes rather than an approximation of it.
#[cfg(test)]
pub(super) fn build_depth_pipeline(
    device: &Device,
    layout: &BindGroupLayout,
    color_format: TextureFormat,
) -> RenderPipeline {
    build_pipeline_with(device, layout, color_format, "fs_depth", false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::shape_bake::{
        BAKE_FOOTPOINT_DIRECTION_MIN_TEXELS, BAKE_SPLIT_MAX_LEVELS, NO_ARC, SPLIT, child_offset,
    };
    use crate::render::style_rows::{SHAPE_ROW_TEXELS, SHAPE_STYLE_ROW_CAP};

    /// The value the shader declares for `name`, as written in the WGSL.
    fn wgsl_const(name: &str) -> String {
        let marker = format!("const {name}: ");
        let line = SHAPE_PASS_SHADER
            .lines()
            .find(|line| line.starts_with(&marker))
            .unwrap_or_else(|| panic!("the shader declares no constant {name}"));
        line.split('=')
            .nth(1)
            .expect("a constant has a value")
            .trim()
            .trim_end_matches(';')
            .trim_end_matches('u')
            .to_string()
    }

    #[test]
    fn the_shader_mirrors_the_bakes_sentinels_and_bounds() {
        assert_eq!(
            wgsl_const("NO_ARC").parse::<f32>().unwrap(),
            NO_ARC.to_f32()
        );
        assert_eq!(wgsl_const("SPLIT").parse::<f32>().unwrap(), SPLIT.to_f32());
        assert_eq!(
            wgsl_const("BAKE_SPLIT_MAX_LEVELS").parse::<u32>().unwrap(),
            BAKE_SPLIT_MAX_LEVELS
        );
        assert_eq!(
            wgsl_const("BAKE_FOOTPOINT_DIRECTION_MIN_TEXELS")
                .parse::<f64>()
                .unwrap(),
            BAKE_FOOTPOINT_DIRECTION_MIN_TEXELS
        );
        assert_eq!(
            wgsl_const("SHAPE_ROW_TEXELS").parse::<u32>().unwrap(),
            SHAPE_ROW_TEXELS
        );
        assert_eq!(
            wgsl_const("SHAPE_STYLE_ROW_CAP").parse::<u32>().unwrap(),
            SHAPE_STYLE_ROW_CAP
        );
    }

    /// The quadrant order the shader steps by has to be the bake's own: the
    /// descent picks a child by comparing against the parent's centre, and a
    /// mirrored table would read the diagonally opposite corner.
    #[test]
    fn the_shaders_child_offsets_match_the_bakes() {
        let source = SHAPE_PASS_SHADER
            .split("fn child_offset")
            .nth(1)
            .expect("the shader declares child_offset");
        assert!(
            source.contains("vec2f(f32(k % 2u) - 0.5, 0.5 - f32(k / 2u)) * 0.5"),
            "child_offset drifted from the bake's own formula"
        );
        // The formula above, evaluated: the quadrants in the order the
        // descent's `2 * (p.y < centre.y) + (p.x >= centre.x)` numbers them.
        let corners = [
            DVec2::new(-0.25, 0.25),
            DVec2::new(0.25, 0.25),
            DVec2::new(-0.25, -0.25),
            DVec2::new(0.25, -0.25),
        ];
        for (k, want) in corners.into_iter().enumerate() {
            assert_eq!(child_offset(k), want, "child {k}");
        }
    }

    #[test]
    fn shape_pass_layouts_are_pinned() {
        assert_eq!(size_of::<ShapeInstance>(), 88, "twenty-two 4-byte scalars");
        assert_eq!(std::mem::offset_of!(ShapeInstance, centre_x), 0);
        assert_eq!(std::mem::offset_of!(ShapeInstance, centre_y), 4);
        assert_eq!(std::mem::offset_of!(ShapeInstance, axis_x), 8);
        assert_eq!(std::mem::offset_of!(ShapeInstance, axis_y), 12);
        assert_eq!(std::mem::offset_of!(ShapeInstance, half_along), 16);
        assert_eq!(std::mem::offset_of!(ShapeInstance, half_across), 20);
        assert_eq!(std::mem::offset_of!(ShapeInstance, region_x), 24);
        assert_eq!(std::mem::offset_of!(ShapeInstance, region_h), 36);
        assert_eq!(std::mem::offset_of!(ShapeInstance, strip_x), 40);
        assert_eq!(std::mem::offset_of!(ShapeInstance, arc_base), 48);
        assert_eq!(std::mem::offset_of!(ShapeInstance, style_row), 52);
        assert_eq!(std::mem::offset_of!(ShapeInstance, origin_x), 56);
        assert_eq!(std::mem::offset_of!(ShapeInstance, texel), 64);
        assert_eq!(std::mem::offset_of!(ShapeInstance, depth), 68);
        assert_eq!(std::mem::offset_of!(ShapeInstance, stroke_base), 72);
        assert_eq!(std::mem::offset_of!(ShapeInstance, stroke_count), 76);
        assert_eq!(std::mem::offset_of!(ShapeInstance, opacity), 80);

        assert_eq!(
            size_of::<ShapeImmediate>(),
            super::super::BAND_OVERLAY_IMMEDIATE_BYTES as usize,
            "the pass fits inside the engine's immediate cap"
        );
        assert_eq!(std::mem::offset_of!(ShapeImmediate, transform), 0);
        assert_eq!(std::mem::offset_of!(ShapeImmediate, world_per_px), 64);
        assert_eq!(std::mem::offset_of!(ShapeImmediate, world_per_m), 68);

        assert_eq!(size_of::<BakeArc>(), 32, "the arc table's stride");
    }

    /// Every struct the shader declares is a flat scalar mirror of a Rust
    /// `#[repr(C)]`: same field names, same order.
    #[test]
    fn the_shaders_instance_fields_match_the_rust_record() {
        let source = SHAPE_PASS_SHADER
            .split("struct ShapeInstance {")
            .nth(1)
            .expect("the shader declares ShapeInstance")
            .split('}')
            .next()
            .expect("the struct closes");
        let fields: Vec<&str> = source
            .lines()
            .filter_map(|line| line.trim().split(':').next())
            .filter(|name| !name.is_empty())
            .collect();
        assert_eq!(
            fields,
            vec![
                "centre_x",
                "centre_y",
                "axis_x",
                "axis_y",
                "half_along",
                "half_across",
                "region_x",
                "region_y",
                "region_w",
                "region_h",
                "strip_x",
                "strip_y",
                "arc_base",
                "style_row",
                "origin_x",
                "origin_y",
                "texel",
                "depth",
                "stroke_base",
                "stroke_count",
                "opacity",
                "pad",
            ]
        );
    }
}

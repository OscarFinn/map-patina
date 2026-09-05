//! Footpoint bake: one shape's ink rasterised to its own small grid, each
//! texel holding the signed depth at its centre (0 rim, 1 deepest, negative
//! outside), the nearest boundary point as an offset from that centre, and
//! the rounded corner that point sits on, if any. A texel beside a corner
//! too small for the grid splits into 2x2 children. Pure CPU; `shape_atlas`
//! places the result, `candidate_distance` reads it back. Every shape gets
//! `BAKE_TEXELS_ACROSS` texels a side, laid out in its own proportions.

use std::f64::consts::{PI, TAU};

use glam::DVec2;
use half::f16;

use super::shape_atlas::ATLAS_MAX_REGION_AXIS;
use super::shape_outline::{OutlineElement, Piece, outline, stroke_pieces, trace_and_brush};
use super::shape_path::trace_path;
use super::shapes::ShapeGeometry;

/// Texels per side every shape bakes at, laid out in its own bbox
/// proportions. Size in metres plays no part: edges and corners reconstruct
/// exactly at any density, and offsets are stored in texel units.
pub(super) const BAKE_TEXELS_ACROSS: u32 = 8;

/// Reconstruction error the fixed density has to stay inside, as a fraction
/// of the shape's own depth — the CI verifier's pass mark.
pub(super) const BAKE_ERROR_TOLERANCE_DEPTH_FRACTION: f64 = 0.03;

/// Reconstruction error the candidate read cannot exceed anywhere, in texels:
/// the nearest of the four surrounding texels is within half a diagonal of
/// the query point, and its footpoint is a real boundary point.
pub(super) const BAKE_CANDIDATE_ERROR_BOUND_TEXELS: f64 = 2.0;

/// Shortest footpoint offset, in texels, still used as a direction: the
/// smallest magnitude a half float tells apart from zero. A short offset is
/// as trustworthy as a long one (half floats keep relative precision), so
/// only an exactly-zero offset names no direction and takes the fallback.
pub(super) const BAKE_FOOTPOINT_DIRECTION_MIN_TEXELS: f64 = 5.96e-8;

/// Margin baked outside the ink's own bounding box, as a fraction of the
/// shape's depth. Near zero: packed shapes leave outside-rim reach moot.
pub(super) const BAKE_OUTER_PAD_DEPTH_FRACTION: f64 = 0.02;

/// Texels either side of the outline that carry an exact footpoint; the
/// distance transform fills everything beyond.
pub(super) const BAKE_EXACT_BAND_TEXELS: f64 = 3.0;

/// Stand-in for "no footpoint yet": beats any real offset, squares safely
/// in f64.
const UNREACHED: f64 = 1e9;

/// The `arc` channel of a texel whose footpoint sits on a straight edge.
/// Negative, so any real table index reads as "this texel is on an arc".
pub(super) const NO_ARC: f16 = f16::NEG_ONE;

/// The `arc` channel of a texel that points at a 2x2 block of children
/// instead of naming a boundary. Distinct from `NO_ARC` and every index.
pub(super) const SPLIT: f16 = f16::from_f32_const(-2.0);

/// How many times a texel may split. Each level halves the spacing beside a
/// corner, so the read's two-spacing bound tightens by the same factor.
pub(super) const BAKE_SPLIT_MAX_LEVELS: u32 = 3;

/// Largest child-block index a half float still holds as an exact integer.
const BAKE_SPLIT_MAX_BLOCKS: usize = 2048;

/// One texel of a bake. `depth` is the signed distance at the texel's centre
/// normalised by the shape's depth; `arc` says how to read `foot`:
///
/// - `NO_ARC`: `foot` is the nearest boundary point, an offset from the
///   texel's own centre in its own units, on a straight edge.
/// - a table index: the same `foot`, on the rounded corner the index names.
/// - `SPLIT`: `foot[0]` is the index of the texel's 2x2 block in the grid's
///   `children`; the read carries on with the child in its own quadrant.
///
/// Everything stored is texel-local, so moving a grid changes none of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct BakeTexel {
    pub depth: f16,
    pub foot: [f16; 2],
    pub arc: f16,
}

impl BakeTexel {
    /// The child block this texel points at, or `None` for a texel that
    /// names a boundary of its own.
    pub fn split_block(&self) -> Option<usize> {
        (self.arc == SPLIT).then(|| self.foot[0].to_f64() as usize)
    }

    /// The texel's four stored halves in the atlas's RGBA order.
    pub fn channels(&self) -> [f16; 4] {
        [self.depth, self.foot[0], self.foot[1], self.arc]
    }

    /// The same texel with its footpoint re-expressed against a centre
    /// `shift` texels away — what the atlas gutter stores when it replicates
    /// a content texel, so every atlas texel reads against its own centre.
    /// The arc index rides along untouched, and a split texel is copied
    /// whole: its offset channels hold a block index, not a direction.
    pub fn shifted(&self, shift: DVec2) -> Self {
        if self.split_block().is_some() {
            return *self;
        }
        BakeTexel {
            depth: self.depth,
            foot: [
                f16::from_f64(self.foot[0].to_f64() - shift.x),
                f16::from_f64(self.foot[1].to_f64() - shift.y),
            ],
            arc: self.arc,
        }
    }
}

/// One rounded corner of a shape's outline, as the read measures against it:
/// `centre` an offset from the grid's `origin` and `radius` a length, both in
/// texel units; `a`/`b` the unit vectors from `centre` to the wedge's two end
/// rays, `reflex` above zero when the wedge runs past a half turn. Grid-local,
/// so a rebase moves the grid and leaves the record alone. A positive radius
/// means the centre lies inside the ink — a convex corner, the only kind
/// baked.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BakeArc {
    pub centre: [f32; 2],
    pub radius: f32,
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub reflex: f32,
}

/// One shape's baked field: `values` row-major over `width` x `height` square
/// texels from `origin`, each holding a depth normalised by `depth`, a
/// footpoint offset and an index into `arcs`. `children` holds the 2x2
/// blocks split texels point at: four ordinary texels at half the spacing.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct BakeGrid {
    pub width: u32,
    pub height: u32,
    pub origin: DVec2,
    pub texel: f64,
    pub depth: f64,
    pub values: Vec<BakeTexel>,
    pub arcs: Vec<BakeArc>,
    pub children: Vec<[BakeTexel; 4]>,
}

impl BakeGrid {
    /// The stored texel at `(i, j)`, row-major.
    pub fn value(&self, i: u32, j: u32) -> BakeTexel {
        self.values[(j * self.width + i) as usize]
    }

    /// Centre of texel `(i, j)`, in the frame `origin` is expressed in.
    pub fn texel_centre(&self, i: u32, j: u32) -> DVec2 {
        self.origin + DVec2::new(i as f64 + 0.5, j as f64 + 0.5) * self.texel
    }

    /// The boundary point texel `(i, j)` names, back in the grid's frame.
    /// Meaningless for a split texel, which names a block instead.
    pub fn footpoint(&self, i: u32, j: u32) -> DVec2 {
        texel_footpoint(&self.value(i, j), self.texel_centre(i, j), self.texel)
    }
}

/// One shape's ink as convex pieces and the loop bounding it, resolved from
/// its own dials — one `trace_and_brush` resolution feeding both, so
/// coverage and outline can never disagree.
pub(super) fn resolve(geometry: &ShapeGeometry) -> (Vec<Piece>, Vec<OutlineElement>) {
    let (trace, brush) = trace_and_brush(geometry);
    let path = trace_path(&geometry.ring, trace);
    (
        stroke_pieces(&path, brush, geometry.fit),
        outline(&path, brush, geometry.fit).elements,
    )
}

/// The bbox, depth and texel size one shape bakes at, before any texels are
/// filled. `None` for a shape with no ink or no depth of its own — nothing to
/// normalise against.
fn plan(pieces: &[Piece], elements: &[OutlineElement], texels_across: u32) -> Option<BakePlan> {
    if pieces.is_empty() || elements.is_empty() {
        return None;
    }
    let (min, max) = bbox(pieces)?;
    let depth = depth_estimate(pieces, elements);
    if depth <= 0.0 || !depth.is_finite() {
        return None;
    }
    let pad = depth * BAKE_OUTER_PAD_DEPTH_FRACTION;
    let origin = min - DVec2::splat(pad);
    let span = (max + DVec2::splat(pad)) - origin;
    let (texel, width, height, limited) = resolution(span, texels_across);
    Some(BakePlan {
        origin,
        texel,
        width,
        height,
        depth,
        limited,
    })
}

/// One shape's grid before it is filled: where it sits, how fine it is, and
/// whether the atlas axis ceiling coarsened it below the count asked for.
struct BakePlan {
    origin: DVec2,
    texel: f64,
    width: u32,
    height: u32,
    depth: f64,
    limited: bool,
}

/// Bakes `pieces`/`elements` (one `resolve` result) at `texels_across` texels
/// a side. `None` for a shape with no ink or no depth. Every value is
/// measured against its own texel's centre, so moving a grid is a move of
/// `origin` alone — what `shape_cache` rebases on.
pub(super) fn bake(
    pieces: &[Piece],
    elements: &[OutlineElement],
    texels_across: u32,
) -> Option<BakeGrid> {
    let plan = plan(pieces, elements, texels_across)?;
    Some(bake_at(
        pieces,
        elements,
        plan.origin,
        plan.texel,
        plan.width,
        plan.height,
        plan.depth,
        true,
    ))
}

/// Texel size and grid dimensions for `texels_across`: one texel size shared
/// by both axes, sized from the bbox area alone so an elongated shape stays
/// elongated, coarsened only where the atlas axis ceiling forces it.
fn resolution(span: DVec2, texels_across: u32) -> (f64, u32, u32, bool) {
    let n = texels_across as f64;
    let ideal = (span.x * span.y / (n * n)).sqrt();
    let mut texel = ideal;

    let axis = ATLAS_MAX_REGION_AXIS as f64;
    let widest = span.x.max(span.y);
    if widest / texel > axis {
        texel = widest / axis;
    }

    let dims = |texel: f64| {
        (
            (span.x / texel).ceil().clamp(1.0, axis) as u32,
            (span.y / texel).ceil().clamp(1.0, axis) as u32,
        )
    };
    let (width, height) = dims(texel);

    (texel, width, height, texel > ideal * (1.0 + 1e-12))
}

/// One bake at a fixed resolution: mask, exact band, transform, split, store.
/// `splitting` off leaves every texel flat — the comparison render's way of
/// seeing the grid without local refinement.
#[allow(clippy::too_many_arguments)]
fn bake_at(
    pieces: &[Piece],
    elements: &[OutlineElement],
    origin: DVec2,
    texel: f64,
    width: u32,
    height: u32,
    depth: f64,
    splitting: bool,
) -> BakeGrid {
    let (w, h) = (width as usize, height as usize);
    let count = w * h;
    let centre = |i: usize, j: usize| origin + DVec2::new(i as f64 + 0.5, j as f64 + 0.5) * texel;

    let mut mask = vec![false; count];
    for j in 0..h {
        for i in 0..w {
            mask[j * w + i] = coverage(centre(i, j), pieces) > 0.0;
        }
    }

    // Where the outline runs: a texel whose 4-neighbourhood straddles the
    // mask edge, plus the grid's own border — a rim sitting on the bbox
    // (a flat edge, at this pad) never flips the mask at all.
    let mut near_rim = vec![false; count];
    for j in 0..h {
        for i in 0..w {
            let idx = j * w + i;
            near_rim[idx] |= i == 0 || j == 0 || i + 1 == w || j + 1 == h;
            if i + 1 < w && mask[idx + 1] != mask[idx] {
                near_rim[idx] = true;
                near_rim[idx + 1] = true;
            }
            if j + 1 < h && mask[idx + w] != mask[idx] {
                near_rim[idx] = true;
                near_rim[idx + w] = true;
            }
        }
    }

    // The exact band: everything within `BAKE_EXACT_BAND_TEXELS` of the rim.
    // Each band texel keeps its own footpoint, so the transform propagates
    // real outline points and can only ever overestimate.
    let band = BAKE_EXACT_BAND_TEXELS.ceil().max(0.0) as i32;
    let mut needs = near_rim.clone();
    for j in 0..h {
        for i in 0..w {
            if !near_rim[j * w + i] {
                continue;
            }
            for dj in -band..=band {
                for di in -band..=band {
                    let (ni, nj) = (i as i32 + di, j as i32 + dj);
                    if ni >= 0 && nj >= 0 && (ni as usize) < w && (nj as usize) < h {
                        needs[nj as usize * w + ni as usize] = true;
                    }
                }
            }
        }
    }

    let mut exact = vec![f64::NAN; count];
    let mut offset = vec![DVec2::splat(UNREACHED); count];
    let mut element_of: Vec<Option<usize>> = vec![None; count];
    for j in 0..h {
        for i in 0..w {
            let idx = j * w + i;
            if !needs[idx] {
                continue;
            }
            let p = centre(i, j);
            let (foot, element) = outline_closest_indexed(p, elements);
            offset[idx] = (foot - p) / texel;
            element_of[idx] = Some(element);
            exact[idx] = p.distance(foot);
        }
    }

    propagate(&mut offset, &mut element_of, w, h);

    // Every texel, not just the band: a corner's cone reaches outward past
    // it. Zero cones keeps the nearest edge, one names that arc, two or more
    // split into children.
    let mut blocks: Vec<[RawChild; 4]> = Vec::new();
    let mut block_of: Vec<Option<usize>> = vec![None; count];
    if splitting {
        for j in 0..h {
            for i in 0..w {
                let idx = j * w + i;
                match name_by_cones(centre(i, j), texel, pieces, elements, depth, &mut blocks) {
                    ConeNaming::Unchanged => {}
                    ConeNaming::Named { offset: o, element } => {
                        offset[idx] = o;
                        element_of[idx] = Some(element);
                    }
                    ConeNaming::Split(block) => block_of[idx] = Some(block),
                }
            }
        }
    }

    let used = element_of.iter().flatten().copied().chain(
        blocks
            .iter()
            .flatten()
            .filter(|child| child.block.is_none())
            .map(|child| child.element),
    );
    let (arcs, slot) = arc_table(used, elements, pieces, origin, texel);

    let mut values = Vec::with_capacity(count);
    for idx in 0..count {
        let distance = if exact[idx].is_nan() {
            offset[idx].length() * texel
        } else {
            exact[idx]
        };
        let signed = if mask[idx] { distance } else { -distance };
        let depth_channel = f16::from_f64(signed / depth);
        values.push(match block_of[idx] {
            Some(block) => split_texel(depth_channel, block),
            None => BakeTexel {
                depth: depth_channel,
                foot: [f16::from_f64(offset[idx].x), f16::from_f64(offset[idx].y)],
                arc: element_of[idx].map_or(NO_ARC, |e| slot[e]),
            },
        });
    }

    let children = blocks
        .iter()
        .map(|block| block.map(|child| child.stored(&slot)))
        .collect();

    BakeGrid {
        width,
        height,
        origin,
        texel,
        depth,
        values,
        arcs,
        children,
    }
}

/// A texel that names a block instead of a boundary: depth as usual, the
/// block's index where the offset would go, `SPLIT` in the arc channel.
fn split_texel(depth: f16, block: usize) -> BakeTexel {
    assert!(
        block < BAKE_SPLIT_MAX_BLOCKS,
        "{block} child blocks: a half float stops holding the pointer exactly"
    );
    BakeTexel {
        depth,
        foot: [f16::from_f64(block as f64), f16::ZERO],
        arc: SPLIT,
    }
}

/// One child before the arc table exists: its exact footpoint as an offset in
/// its own texel units, the outline element that footpoint sits on, its
/// normalised signed depth, and the block it splits into if it does.
#[derive(Clone, Copy, Default)]
struct RawChild {
    offset: DVec2,
    element: usize,
    depth: f64,
    block: Option<usize>,
}

impl RawChild {
    /// The child as it is stored, once the arc table has slot numbers.
    fn stored(&self, slot: &[f16]) -> BakeTexel {
        let depth = f16::from_f64(self.depth);
        match self.block {
            Some(block) => split_texel(depth, block),
            None => BakeTexel {
                depth,
                foot: [f16::from_f64(self.offset.x), f16::from_f64(self.offset.y)],
                arc: slot[self.element],
            },
        }
    }
}

/// Where child `k` of a block sits, as a fraction of the parent texel's
/// size: row-major from the top-left, the order the read's quadrant test
/// picks by.
pub(super) fn child_offset(k: usize) -> DVec2 {
    DVec2::new((k % 2) as f64 - 0.5, 0.5 - (k / 2) as f64) * 0.5
}

/// Whether the cell of side `size` at `centre` overlaps an arc's cone: the
/// wedge from `arc_centre` through `[start, end]`, any distance outward.
/// They overlap when a cell corner lies in the wedge, a bounding ray
/// crosses a cell side, or the apex lies inside the cell.
fn arc_cone_overlaps_cell(
    arc_centre: DVec2,
    start: f64,
    end: f64,
    centre: DVec2,
    size: f64,
) -> bool {
    let half = size * 0.5;
    let min = centre - DVec2::splat(half);
    let max = centre + DVec2::splat(half);
    if (min.x..=max.x).contains(&arc_centre.x) && (min.y..=max.y).contains(&arc_centre.y) {
        return true;
    }

    let corners = [
        DVec2::new(min.x, min.y),
        DVec2::new(max.x, min.y),
        DVec2::new(max.x, max.y),
        DVec2::new(min.x, max.y),
    ];
    let in_cone = |p: DVec2| {
        let angle = (p - arc_centre).y.atan2((p - arc_centre).x);
        (angle - start).rem_euclid(TAU) <= end - start
    };
    if corners.iter().any(|&c| in_cone(c)) {
        return true;
    }

    let edges = [
        (corners[0], corners[1]),
        (corners[1], corners[2]),
        (corners[2], corners[3]),
        (corners[3], corners[0]),
    ];
    let ray_crosses = |dir: DVec2| {
        edges
            .iter()
            .any(|&(a, b)| ray_crosses_segment(arc_centre, dir, a, b))
    };
    ray_crosses(DVec2::new(start.cos(), start.sin()))
        || ray_crosses(DVec2::new(end.cos(), end.sin()))
}

/// Whether the ray from `origin` along unit `dir` (`t >= 0`) crosses the
/// segment `a`-`b`.
fn ray_crosses_segment(origin: DVec2, dir: DVec2, a: DVec2, b: DVec2) -> bool {
    let along = b - a;
    let to_a = a - origin;
    let denom = along.perp_dot(dir);
    if denom.abs() < 1e-12 {
        return false;
    }
    let t = along.perp_dot(to_a) / denom;
    let u = dir.perp_dot(to_a) / denom;
    t >= 0.0 && (0.0..=1.0).contains(&u)
}

/// Every arc element whose cone overlaps the cell at `centre`/`size`, by
/// index into `elements`.
fn cones_over_cell(centre: DVec2, size: f64, elements: &[OutlineElement]) -> Vec<usize> {
    elements
        .iter()
        .enumerate()
        .filter_map(|(index, element)| {
            let OutlineElement::Arc {
                centre: arc,
                start,
                end,
                ..
            } = *element
            else {
                return None;
            };
            arc_cone_overlaps_cell(DVec2::from(arc), start, end, centre, size).then_some(index)
        })
        .collect()
}

/// What a grid texel's own cone test decides: leave it as the plain
/// nearest-edge pass already left it, force it onto one arc, or hand back
/// the block its 2x2 children split into.
enum ConeNaming {
    Unchanged,
    Named { offset: DVec2, element: usize },
    Split(usize),
}

/// One grid texel's cone decision. A one-cone texel's footpoint is measured
/// against that arc, so the read's arc branch serves every pixel near the
/// corner; the nearest-edge footpoint it already holds is kept otherwise.
fn name_by_cones(
    centre: DVec2,
    size: f64,
    pieces: &[Piece],
    elements: &[OutlineElement],
    depth: f64,
    blocks: &mut Vec<[RawChild; 4]>,
) -> ConeNaming {
    let cones = cones_over_cell(centre, size, elements);
    match cones.len() {
        0 => ConeNaming::Unchanged,
        1 => {
            let element = cones[0];
            let foot = element_closest(centre, &elements[element]);
            ConeNaming::Named {
                offset: (foot - centre) / size,
                element,
            }
        }
        _ => {
            let index = blocks.len();
            blocks.push(Default::default());
            let child_size = size * 0.5;
            let mut block = [RawChild::default(); 4];
            for (k, child) in block.iter_mut().enumerate() {
                let p = centre + child_offset(k) * size;
                *child = refine(p, child_size, 1, pieces, elements, depth, blocks);
            }
            blocks[index] = block;
            ConeNaming::Split(index)
        }
    }
}

/// One cell's reading, and its block of children where two or more cones
/// overlap it: each quarter is tested the same way, down to
/// `BAKE_SPLIT_MAX_LEVELS`. At the cap a cell names the cone nearest its
/// centre.
#[allow(clippy::too_many_arguments)]
fn refine(
    centre: DVec2,
    size: f64,
    level: u32,
    pieces: &[Piece],
    elements: &[OutlineElement],
    depth: f64,
    blocks: &mut Vec<[RawChild; 4]>,
) -> RawChild {
    let (global_foot, global_element) = outline_closest_indexed(centre, elements);
    let distance = centre.distance(global_foot);
    let signed = if coverage(centre, pieces) > 0.0 {
        distance
    } else {
        -distance
    };
    let depth_norm = signed / depth;

    let cones = cones_over_cell(centre, size, elements);
    if cones.len() >= 2 && level < BAKE_SPLIT_MAX_LEVELS {
        let index = blocks.len();
        blocks.push(Default::default());
        let child_size = size * 0.5;
        let mut block = [RawChild::default(); 4];
        for (k, child) in block.iter_mut().enumerate() {
            let p = centre + child_offset(k) * size;
            *child = refine(p, child_size, level + 1, pieces, elements, depth, blocks);
        }
        blocks[index] = block;
        // The block is what a split texel points at; its own offset and
        // element are meaningless and never read.
        return RawChild {
            offset: DVec2::ZERO,
            element: 0,
            depth: depth_norm,
            block: Some(index),
        };
    }

    let element = match cones.len() {
        0 => global_element,
        1 => cones[0],
        _ => cones
            .into_iter()
            .min_by(|&a, &b| {
                let da = element_closest(centre, &elements[a]).distance_squared(centre);
                let db = element_closest(centre, &elements[b]).distance_squared(centre);
                da.total_cmp(&db)
            })
            .expect("two or more cones matched"),
    };
    let foot = if element == global_element {
        global_foot
    } else {
        element_closest(centre, &elements[element])
    };
    RawChild {
        offset: (foot - centre) / size,
        element,
        depth: depth_norm,
        block: None,
    }
}

/// The grid's arc table and the index each outline element stores in its
/// texels: one grid-local record per rounded corner some texel or child
/// points at; every other element gets `NO_ARC`. A recorded arc's centre
/// sits inside the ink, which `radius - |p - centre|` relies on.
fn arc_table(
    used: impl Iterator<Item = usize>,
    elements: &[OutlineElement],
    pieces: &[Piece],
    origin: DVec2,
    texel: f64,
) -> (Vec<BakeArc>, Vec<f16>) {
    let mut arcs = Vec::new();
    let mut slot = vec![NO_ARC; elements.len()];
    for element in used {
        if slot[element] != NO_ARC {
            continue;
        }
        let OutlineElement::Arc {
            centre,
            radius,
            start,
            end,
        } = elements[element]
        else {
            continue;
        };
        let centre = DVec2::from(centre);
        let signed = if coverage(centre, pieces) > 0.0 {
            radius
        } else {
            -radius
        };
        assert!(
            signed > 0.0,
            "concave arc at {centre} radius {radius}: the bake only handles \
             corners whose centre sits inside the ink"
        );
        let local = (centre - origin) / texel;
        slot[element] = f16::from_f64(arcs.len() as f64);
        arcs.push(BakeArc {
            centre: [local.x as f32, local.y as f32],
            radius: (signed / texel) as f32,
            a: [start.cos() as f32, start.sin() as f32],
            b: [end.cos() as f32, end.sin() as f32],
            reflex: if end - start > PI { 1.0 } else { 0.0 },
        });
    }
    (arcs, slot)
}

/// The read: a bake back into a signed distance at `p`, positive inside, in
/// the grid's own units. The shape shader mirrors this exactly.
///
/// Each of the four texels around `p` names a piece of boundary the whole
/// shape lies on one side of, so `p`'s signed distance to it is at or above
/// the true depth, and the minimum of the four is the answer:
///
/// - A straight edge (`arc == NO_ARC`): the offset meets the boundary at a
///   right angle, so the texel names a tangent line — footpoint, offset as
///   normal, depth sign saying which way is inward. A flat wall gives four
///   copies of one line, a crease the min of two: exact at any density.
/// - A rounded corner (`arc` indexing the table): within the arc's span the
///   value is `r - |p - c|`, the distance to the circle; outside it, the
///   distance to the tangent line at the nearer endpoint, which is the
///   adjoining straight edge.
/// - A split texel (`arc == SPLIT`): descend first. Compare `p` to the
///   texel's centre, take the child of its block in that quadrant, halve the
///   centre step and size, repeat until the child names a boundary. The bake
///   splits no deeper than `BAKE_SPLIT_MAX_LEVELS`, which bounds the loop.
///
/// A texel whose offset is too short to normalise sits on the boundary
/// itself and falls back to plain distance, unsigned; any supporting
/// candidate outranks it, since mixing the two bends a wall near the rim.
pub(super) fn candidate_distance(grid: &BakeGrid, p: DVec2) -> f64 {
    let (i0, i1, j0, j1) = surrounding_texels(grid, p);
    let mut supported = f64::INFINITY;
    let mut fallback = f64::INFINITY;
    for (i, j) in [(i0, j0), (i1, j0), (i0, j1), (i1, j1)] {
        let (texel, centre, size) = resolved_texel(grid, i, j, p);
        match texel_support(grid, &texel, centre, size, p) {
            Some(value) => supported = supported.min(value),
            None => fallback = fallback.min(p.distance(texel_footpoint(&texel, centre, size))),
        }
    }
    if supported.is_finite() {
        supported
    } else {
        fallback
    }
}

/// The texel a read of `p` at grid texel `(i, j)` ends up measuring against,
/// with that texel's own centre and size: `(i, j)` itself unless it is split,
/// in which case the descent picks one child per level by quadrant.
pub(super) fn resolved_texel(grid: &BakeGrid, i: u32, j: u32, p: DVec2) -> (BakeTexel, DVec2, f64) {
    let mut texel = grid.value(i, j);
    let mut centre = grid.texel_centre(i, j);
    let mut size = grid.texel;
    for _ in 0..BAKE_SPLIT_MAX_LEVELS {
        let Some(block) = texel.split_block() else {
            break;
        };
        let k = 2 * usize::from(p.y < centre.y) + usize::from(p.x >= centre.x);
        centre += child_offset(k) * size;
        size *= 0.5;
        texel = grid.children[block][k];
    }
    (texel, centre, size)
}

/// The boundary point a texel names, given the centre and size it was stored
/// against.
pub(super) fn texel_footpoint(texel: &BakeTexel, centre: DVec2, size: f64) -> DVec2 {
    centre + DVec2::new(texel.foot[0].to_f64(), texel.foot[1].to_f64()) * size
}

/// The four texel indices a read of `p` draws on, as `(i0, i1, j0, j1)`.
pub(super) fn surrounding_texels(grid: &BakeGrid, p: DVec2) -> (u32, u32, u32, u32) {
    let local = (p - grid.origin) / grid.texel - DVec2::splat(0.5);
    let pick = |v: f64, n: u32| -> (u32, u32) {
        let last = (n - 1) as i64;
        let low = (v.floor() as i64).clamp(0, last);
        (low as u32, (low + 1).clamp(0, last) as u32)
    };
    let (i0, i1) = pick(local.x, grid.width);
    let (j0, j1) = pick(local.y, grid.height);
    (i0, i1, j0, j1)
}

/// One candidate texel's value at `p`: the signed distance to the boundary
/// that texel names. `None` for a texel whose offset names no direction —
/// the caller's fallback.
pub(super) fn candidate_support(grid: &BakeGrid, i: u32, j: u32, p: DVec2) -> Option<f64> {
    let (texel, centre, size) = resolved_texel(grid, i, j, p);
    texel_support(grid, &texel, centre, size, p)
}

/// One resolved texel's value at `p`, measured at the `centre` and `size` it
/// was stored against.
fn texel_support(
    grid: &BakeGrid,
    texel: &BakeTexel,
    centre: DVec2,
    size: f64,
    p: DVec2,
) -> Option<f64> {
    let offset = DVec2::new(texel.foot[0].to_f64(), texel.foot[1].to_f64());
    if offset.length() < BAKE_FOOTPOINT_DIRECTION_MIN_TEXELS {
        return None;
    }
    let arc = texel.arc.to_f64();
    if arc >= 0.0 {
        return Some(arc_support(grid, &grid.arcs[arc as usize], p));
    }
    let foot = centre + offset * size;
    let inward_sign = if texel.depth.to_f64() < 0.0 {
        1.0
    } else {
        -1.0
    };
    Some((p - foot).dot(offset.normalize() * inward_sign))
}

/// `p`'s signed distance to one rounded corner: to the circle within the
/// wedge from `a` to `b`, to the tangent line at the nearer endpoint outside
/// it.
fn arc_support(grid: &BakeGrid, arc: &BakeArc, p: DVec2) -> f64 {
    let centre = grid.origin + DVec2::new(arc.centre[0] as f64, arc.centre[1] as f64) * grid.texel;
    arc_value(
        centre,
        arc.radius as f64 * grid.texel,
        DVec2::new(arc.a[0] as f64, arc.a[1] as f64),
        DVec2::new(arc.b[0] as f64, arc.b[1] as f64),
        arc.reflex as f64,
        p,
    )
}

/// The arc branch itself: one corner's circle of `radius` about `centre`,
/// the wedge between `a` and `b` its rounded span, valued at `p`. `reflex`
/// above zero means the wedge runs past a half turn, so it is read as
/// everything except the complementary wedge from `b` back to `a`.
fn arc_value(centre: DVec2, radius: f64, a: DVec2, b: DVec2, reflex: f64, p: DVec2) -> f64 {
    let v = p - centre;
    let inside = if reflex == 0.0 {
        a.perp_dot(v) >= 0.0 && v.perp_dot(b) >= 0.0
    } else {
        !(b.perp_dot(v) > 0.0 && v.perp_dot(a) > 0.0)
    };
    if inside {
        radius - v.length()
    } else {
        radius - v.dot(a).max(v.dot(b))
    }
}

/// The verifier: probes the read against the analytic distance, and finds
/// the coarsest density a shape gets away with. Test-side only.
#[cfg(test)]
mod verify {
    use super::*;

    /// Texels across the probing loop starts from, before any doubling.
    pub(in crate::render) const BAKE_START_TEXELS_ACROSS: u32 = 2;

    /// What the probing loop settled on, alongside the grid it produced.
    #[derive(Clone, Debug)]
    pub(in crate::render) struct BakeOutcome {
        pub grid: BakeGrid,
        /// Bakes the loop ran, the accepted one included.
        pub attempts: u32,
        /// Worst probe error of the accepted grid, in world units.
        pub error: f64,
        /// A ceiling, not the tolerance, ended the loop.
        pub limited: bool,
    }

    /// Bakes at the coarsest count meeting the tolerance, doubling from
    /// `BAKE_START_TEXELS_ACROSS` — the measurement that says how low the
    /// fixed count can go.
    pub(in crate::render) fn bake_measured(
        pieces: &[Piece],
        elements: &[OutlineElement],
    ) -> Option<BakeOutcome> {
        let mut texels_across = BAKE_START_TEXELS_ACROSS;
        let mut attempts = 0;
        loop {
            let plan = plan(pieces, elements, texels_across)?;
            let tolerance = plan.depth * BAKE_ERROR_TOLERANCE_DEPTH_FRACTION;
            let grid = bake_at(
                pieces,
                elements,
                plan.origin,
                plan.texel,
                plan.width,
                plan.height,
                plan.depth,
                true,
            );
            let error = probe_error(&grid, pieces, elements);
            attempts += 1;
            if error <= tolerance || plan.limited {
                return Some(BakeOutcome {
                    grid,
                    attempts,
                    error,
                    limited: plan.limited,
                });
            }
            texels_across *= 2;
        }
    }

    /// The points a bake is verified at: every texel centre, and every point
    /// midway between four of them — the furthest a query can sit from all
    /// four candidates it will be reconstructed from.
    pub(in crate::render) fn probe_points(grid: &BakeGrid) -> Vec<DVec2> {
        let mut points = Vec::with_capacity((grid.width * grid.height) as usize * 2);
        for j in 0..grid.height {
            for i in 0..grid.width {
                points.push(grid.texel_centre(i, j));
                if i + 1 < grid.width && j + 1 < grid.height {
                    points.push(grid.texel_centre(i, j) + DVec2::splat(0.5 * grid.texel));
                }
            }
        }
        points
    }

    /// Worst gap between the candidate read and the analytic distance over
    /// the probe lattice, in world units.
    pub(in crate::render) fn probe_error(
        grid: &BakeGrid,
        pieces: &[Piece],
        elements: &[OutlineElement],
    ) -> f64 {
        probe_points(grid)
            .into_iter()
            .map(|p| (candidate_distance(grid, p) - analytic_distance(p, pieces, elements)).abs())
            .fold(0.0, f64::max)
    }

    /// `candidate_distance` normalised the way the stored depth channel is.
    pub(in crate::render) fn candidate_depth(grid: &BakeGrid, p: DVec2) -> f64 {
        candidate_distance(grid, p) / grid.depth
    }

    /// The answer the bake approximates: the exact distance to the outline,
    /// signed by the ink's own coverage.
    pub(in crate::render) fn analytic_distance(
        p: DVec2,
        pieces: &[Piece],
        elements: &[OutlineElement],
    ) -> f64 {
        let d = outline_distance(p, elements);
        if coverage(p, pieces) > 0.0 { d } else { -d }
    }
}

/// Two-pass vector distance transform (forward then backward, eight
/// neighbours between them): every texel takes the shortest footpoint offset
/// any neighbour can hand it, so the seeds' sub-texel footpoints reach the
/// whole grid. Offsets are in texel units, and the outline element a
/// footpoint came from travels with it.
fn propagate(offset: &mut [DVec2], element: &mut [Option<usize>], w: usize, h: usize) {
    fn relax(
        offset: &mut [DVec2],
        element: &mut [Option<usize>],
        idx: usize,
        from: usize,
        step: DVec2,
    ) {
        let candidate = offset[from] + step;
        if candidate.length_squared() < offset[idx].length_squared() {
            offset[idx] = candidate;
            element[idx] = element[from];
        }
    }
    for j in 0..h {
        for i in 0..w {
            let idx = j * w + i;
            if i > 0 {
                relax(offset, element, idx, idx - 1, DVec2::new(-1.0, 0.0));
            }
            if j > 0 {
                relax(offset, element, idx, idx - w, DVec2::new(0.0, -1.0));
                if i > 0 {
                    relax(offset, element, idx, idx - w - 1, DVec2::new(-1.0, -1.0));
                }
                if i + 1 < w {
                    relax(offset, element, idx, idx - w + 1, DVec2::new(1.0, -1.0));
                }
            }
        }
    }
    for j in (0..h).rev() {
        for i in (0..w).rev() {
            let idx = j * w + i;
            if i + 1 < w {
                relax(offset, element, idx, idx + 1, DVec2::new(1.0, 0.0));
            }
            if j + 1 < h {
                relax(offset, element, idx, idx + w, DVec2::new(0.0, 1.0));
                if i + 1 < w {
                    relax(offset, element, idx, idx + w + 1, DVec2::new(1.0, 1.0));
                }
                if i > 0 {
                    relax(offset, element, idx, idx + w - 1, DVec2::new(-1.0, 1.0));
                }
            }
        }
    }
}

/// The ink's bounding box: every piece's reach, stroke radii included.
/// `None` when the pieces carry no points at all.
pub(super) fn bbox(pieces: &[Piece]) -> Option<(DVec2, DVec2)> {
    let mut min = DVec2::splat(f64::INFINITY);
    let mut max = DVec2::splat(f64::NEG_INFINITY);
    let mut grow = |p: DVec2, r: f64| {
        min = min.min(p - DVec2::splat(r));
        max = max.max(p + DVec2::splat(r));
    };
    for piece in pieces {
        match piece {
            Piece::Poly { pts, radii } => {
                for (&p, &r) in pts.iter().zip(radii) {
                    grow(p, r);
                }
            }
            Piece::Seg { a, b, ra, rb } => {
                grow(*a, *ra);
                grow(*b, *rb);
            }
        }
    }
    (min.x <= max.x).then_some((min, max))
}

/// A box around the ink that need not lie on the map axes: `centre` its
/// middle, `axis` the unit vector along its first side, and `half` the two
/// half-extents, `x` along `axis` and `y` along the quarter turn from it.
/// Same frame as `bbox`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct OrientedBox {
    pub centre: DVec2,
    pub axis: DVec2,
    pub half: DVec2,
}

impl OrientedBox {
    /// The quarter turn from `axis`, the direction `half.y` runs along.
    pub fn across(&self) -> DVec2 {
        DVec2::new(-self.axis.y, self.axis.x)
    }
}

/// The smallest-area box around the ink over a fixed set of directions: every
/// edge of every piece, plus the map x-axis. A least-area box always lies
/// flush against an edge, and keeping the x-axis in the set means the answer
/// is never worse than `bbox`. `None` when the pieces carry no points at all.
pub(super) fn oriented_box(pieces: &[Piece]) -> Option<OrientedBox> {
    let mut points: Vec<(DVec2, f64)> = Vec::new();
    let mut axes = vec![DVec2::X];
    for piece in pieces {
        match piece {
            Piece::Poly { pts, radii } => {
                for (i, (&p, &r)) in pts.iter().zip(radii).enumerate() {
                    points.push((p, r));
                    if let Some(axis) = (pts[(i + 1) % pts.len()] - p).try_normalize() {
                        axes.push(axis);
                    }
                }
            }
            Piece::Seg { a, b, ra, rb } => {
                points.push((*a, *ra));
                points.push((*b, *rb));
                if let Some(axis) = (*b - *a).try_normalize() {
                    axes.push(axis);
                }
            }
        }
    }
    if points.is_empty() {
        return None;
    }

    let mut best: Option<OrientedBox> = None;
    let mut best_area = f64::INFINITY;
    for axis in axes {
        let across = DVec2::new(-axis.y, axis.x);
        let mut min = DVec2::splat(f64::INFINITY);
        let mut max = DVec2::splat(f64::NEG_INFINITY);
        for &(p, r) in &points {
            let projected = DVec2::new(p.dot(axis), p.dot(across));
            min = min.min(projected - DVec2::splat(r));
            max = max.max(projected + DVec2::splat(r));
        }
        let half = (max - min) * 0.5;
        let area = half.x * half.y;
        if area < best_area {
            best_area = area;
            let mid = (min + max) * 0.5;
            best = Some(OrientedBox {
                centre: axis * mid.x + across * mid.y,
                axis,
                half,
            });
        }
    }
    best
}

/// Lower bound on the ink's deepest point: outline distance sampled at the
/// moved polygon's own points and their centroid. Never the true inradius,
/// so a normalised 1.0 can sit a touch short of the real deepest texel.
pub(super) fn depth_estimate(pieces: &[Piece], elements: &[OutlineElement]) -> f64 {
    let mut samples: Vec<DVec2> = Vec::new();
    for piece in pieces {
        match piece {
            Piece::Poly { pts, .. } => samples.extend_from_slice(pts),
            Piece::Seg { a, b, .. } => samples.extend_from_slice(&[*a, *b]),
        }
    }
    if samples.is_empty() {
        return 0.0;
    }
    let centroid = samples.iter().fold(DVec2::ZERO, |acc, &p| acc + p) / samples.len() as f64;
    samples
        .iter()
        .map(|&p| outline_distance(p, elements))
        .fold(outline_distance(centroid, elements), f64::max)
}

/// How deep `p` sits inside the ink: the deepest of the pieces covering it,
/// at or below 0 outside them all.
pub(super) fn coverage(p: DVec2, pieces: &[Piece]) -> f64 {
    pieces
        .iter()
        .map(|piece| piece_depth(p, piece))
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Depth of `p` inside one convex piece: positive inside, 0 on its boundary.
fn piece_depth(p: DVec2, piece: &Piece) -> f64 {
    match piece {
        Piece::Poly { pts, radii } => poly_depth(p, pts, radii),
        Piece::Seg { a, b, ra, rb } => capsule_depth(p, *a, *b, *ra, *rb),
    }
}

/// Depth inside a moved polygon: nearest-edge distance plus the stroke
/// radius interpolated to that edge's nearest point, negative outside.
/// Even-odd crossings decide inside, so the run may be non-convex.
fn poly_depth(p: DVec2, pts: &[DVec2], radii: &[f64]) -> f64 {
    let n = pts.len();
    if n == 0 {
        return f64::NEG_INFINITY;
    }
    let mut best = f64::INFINITY;
    let mut radius = 0.0;
    let mut inside = false;
    for i in 0..n {
        let j = (i + 1) % n;
        let (a, b) = (pts[i], pts[j]);
        let ab = b - a;
        let len_sq = ab.dot(ab);
        let t = if len_sq > 0.0 {
            ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dist = p.distance(a + ab * t);
        if dist < best {
            best = dist;
            radius = radii[i] + (radii[j] - radii[i]) * t;
        }
        if (a.y > p.y) != (b.y > p.y) {
            let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if x > p.x {
                inside = !inside;
            }
        }
    }
    if inside { best + radius } else { -best }
}

/// Depth inside the uneven capsule stroking `a`-`b` at radii `ra`/`rb` —
/// covers even radii and the degenerate disc (`a == b`) alike.
fn capsule_depth(p: DVec2, a: DVec2, b: DVec2, ra: f64, rb: f64) -> f64 {
    let d = b - a;
    let len = d.length();
    let drop = ra - rb;
    if len <= drop.abs() {
        return if ra >= rb {
            ra - p.distance(a)
        } else {
            rb - p.distance(b)
        };
    }
    if drop == 0.0 {
        let t = ((p - a).dot(d) / d.dot(d)).clamp(0.0, 1.0);
        return ra - p.distance(a + d * t);
    }
    let along = d / len;
    let lean = drop / len;
    let spread = (1.0 - lean * lean).sqrt();
    let from_a = p - a;
    let reach = from_a.dot(along);
    if reach <= ra * lean {
        return ra - from_a.length();
    }
    if reach >= len + rb * lean {
        return rb - p.distance(b);
    }
    ra - (reach * lean + from_a.perp_dot(along).abs() * spread)
}

/// The point of one outline element nearest `p`.
fn element_closest(p: DVec2, element: &OutlineElement) -> DVec2 {
    match *element {
        OutlineElement::Seg { a, b } => {
            let (a, b) = (DVec2::from(a), DVec2::from(b));
            let ab = b - a;
            let len_sq = ab.dot(ab);
            let t = if len_sq > 0.0 {
                ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            a + ab * t
        }
        OutlineElement::Arc {
            centre,
            radius,
            start,
            end,
        } => {
            let centre = DVec2::from(centre);
            let from_centre = p - centre;
            let angle = from_centre.y.atan2(from_centre.x);
            if (angle - start).rem_euclid(TAU) <= end - start {
                let dir = if from_centre.length_squared() > 0.0 {
                    from_centre.normalize()
                } else {
                    DVec2::new(start.cos(), start.sin())
                };
                centre + dir * radius
            } else {
                let a = centre + DVec2::new(start.cos(), start.sin()) * radius;
                let b = centre + DVec2::new(end.cos(), end.sin()) * radius;
                if p.distance_squared(a) <= p.distance_squared(b) {
                    a
                } else {
                    b
                }
            }
        }
    }
}

/// The point of the assembled outline nearest `p` — the nearest element's.
pub(super) fn outline_closest(p: DVec2, elements: &[OutlineElement]) -> DVec2 {
    outline_closest_indexed(p, elements).0
}

/// The nearest outline point to `p` and the index of the element it sits on.
pub(super) fn outline_closest_indexed(p: DVec2, elements: &[OutlineElement]) -> (DVec2, usize) {
    let mut best = DVec2::ZERO;
    let mut best_index = 0;
    let mut best_sq = f64::INFINITY;
    for (index, element) in elements.iter().enumerate() {
        let candidate = element_closest(p, element);
        let sq = p.distance_squared(candidate);
        if sq < best_sq {
            best_sq = sq;
            best = candidate;
            best_index = index;
        }
    }
    (best, best_index)
}

/// Unsigned distance from `p` to the assembled outline. 0 on the outline
/// itself — the bake's own reference measure.
pub(super) fn outline_distance(p: DVec2, elements: &[OutlineElement]) -> f64 {
    p.distance(outline_closest(p, elements))
}

#[cfg(test)]
mod tests {
    use super::verify::*;
    use super::*;
    use crate::camera::{world_units_per_metre, world_y_to_lat};
    use crate::render::shape_atlas::{ATLAS_MAX_REGION_AXIS, AtlasAllocator};
    use crate::render::shape_cache::ShapeCache;
    use crate::render::shape_outline::{CORNER_WRAP_LIMIT, HullFit};
    use crate::render::shape_test_shapes::{
        BRUSH_FRACTIONS, OFF_AXIS_DEGREES, fits_rings, hull_with, ring_span, rotated_ring,
        square_ring, sweep_rings,
    };
    use crate::render::shapes::HullAlign;
    use std::io::Write;
    use std::time::Instant;

    fn baked(hull: &ShapeGeometry) -> BakeGrid {
        let (pieces, elements) = resolve(hull);
        bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("a hull with ink and depth bakes")
    }

    /// Worst rim error the harness decagon sweep allows, in metres: about
    /// one screen pixel at zoom 18, the visible-error pass mark.
    const BAKE_RIM_TOLERANCE_M: f64 = 0.25;

    /// Brush radii the bake tests sweep over, hairline to heavy. The heavy
    /// end is where corners round into arcs several texels across.
    const SWEEP_BRUSHES: [f64; 5] = [0.5, 2.0, 6.0, 12.0, 20.0];

    /// How many of `SWEEP_BRUSHES`, from the heavy end, count as heavy.
    const HEAVY_BRUSHES: usize = 2;

    /// Counts the rim and tolerance sweeps run at: `BAKE_TEXELS_ACROSS`
    /// itself plus a spread either side, so a choice can be read off the
    /// printed table.
    const BAKE_SWEEP_COUNTS: [u32; 4] = [8, 12, 16, 24];

    /// Every hull the bake tests sweep: both ring families, brushes from
    /// hairline to heavy (wide corner arcs strain the read), both fits.
    fn sweep_hulls() -> Vec<ShapeGeometry> {
        let mut rings: Vec<Vec<[f64; 2]>> = sweep_rings();
        rings.extend(fits_rings().into_iter().map(|(_, ring)| ring));
        let mut hulls = Vec::new();
        for ring in rings {
            for &brush in &SWEEP_BRUSHES {
                for fit in [HullFit::Adjusting, HullFit::Consistent] {
                    hulls.push(ShapeGeometry {
                        fit,
                        ..hull_with(ring.clone(), brush)
                    });
                }
            }
        }
        hulls
    }

    /// Every point the boxes are built from, with the radius it carries.
    fn piece_points(pieces: &[Piece]) -> Vec<(DVec2, f64)> {
        let mut points = Vec::new();
        for piece in pieces {
            match piece {
                Piece::Poly { pts, radii } => {
                    points.extend(pts.iter().copied().zip(radii.iter().copied()));
                }
                Piece::Seg { a, b, ra, rb } => points.extend([(*a, *ra), (*b, *rb)]),
            }
        }
        points
    }

    /// Every hull the oriented box is checked over: the fit families and the
    /// square, each also turned off the map axes, at both brushes.
    fn box_hulls() -> Vec<(String, ShapeGeometry)> {
        let mut rings: Vec<(String, Vec<[f64; 2]>)> = fits_rings()
            .into_iter()
            .map(|(name, ring)| (name.to_string(), ring))
            .collect();
        rings.push(("square".into(), square_ring(1.0)));

        let mut hulls = Vec::new();
        for (name, ring) in rings {
            for turned in [false, true] {
                let ring = if turned {
                    rotated_ring(&ring, OFF_AXIS_DEGREES)
                } else {
                    ring.clone()
                };
                for fraction in BRUSH_FRACTIONS {
                    let label = if turned {
                        format!("{name} turned@{fraction}")
                    } else {
                        format!("{name}@{fraction}")
                    };
                    let brush = ring_span(&ring) * fraction;
                    hulls.push((label, hull_with(ring.clone(), brush)));
                }
            }
        }
        hulls
    }

    /// The oriented box's two promises: the ink sits inside it, and it never
    /// covers more ground than `bbox`.
    #[test]
    fn the_oriented_box_holds_every_point_and_never_beats_the_bbox() {
        for (name, hull) in box_hulls() {
            let (pieces, _) = resolve(&hull);
            let (min, max) = bbox(&pieces).expect("the hull has ink");
            let oriented = oriented_box(&pieces).expect("the hull has ink");
            let slack = (max - min).max_element() * 1e-12;

            for (p, r) in piece_points(&pieces) {
                let from_centre = p - oriented.centre;
                let along = from_centre.dot(oriented.axis).abs() + r;
                let across = from_centre.dot(oriented.across()).abs() + r;
                assert!(
                    along <= oriented.half.x + slack,
                    "{name}: {p} reaches {along} along the axis, past {}",
                    oriented.half.x
                );
                assert!(
                    across <= oriented.half.y + slack,
                    "{name}: {p} reaches {across} across the axis, past {}",
                    oriented.half.y
                );
            }

            let bbox_area = (max.x - min.x) * (max.y - min.y);
            let box_area = 4.0 * oriented.half.x * oriented.half.y;
            assert!(
                box_area <= bbox_area * (1.0 + 1e-12),
                "{name}: the oriented box covers {box_area} against the bbox's {bbox_area}"
            );
        }
    }

    /// A shape already lying on the map axes keeps the box it had.
    #[test]
    fn an_axis_aligned_squares_box_is_its_bbox() {
        let ring = square_ring(1.0);
        for fraction in BRUSH_FRACTIONS {
            let (pieces, _) = resolve(&hull_with(ring.clone(), ring_span(&ring) * fraction));
            let (min, max) = bbox(&pieces).expect("the square has ink");
            let oriented = oriented_box(&pieces).expect("the square has ink");
            assert_eq!(oriented.axis, DVec2::X);
            assert_eq!(oriented.centre, (min + max) * 0.5);
            assert_eq!(oriented.half, (max - min) * 0.5);
        }
    }

    /// A lone disc names no direction of its own, so it takes the x-axis.
    #[test]
    fn a_lone_discs_box_is_its_bbox() {
        let at = DVec2::new(3.0, -1.0);
        let pieces = vec![Piece::Seg {
            a: at,
            b: at,
            ra: 2.0,
            rb: 2.0,
        }];
        let (min, max) = bbox(&pieces).expect("the disc has ink");
        let oriented = oriented_box(&pieces).expect("the disc has ink");
        assert_eq!(oriented.axis, DVec2::X);
        assert_eq!(oriented.centre, (min + max) * 0.5);
        assert_eq!(oriented.half, (max - min) * 0.5);
    }

    /// Four cases the cone test has to get right: a cell with a corner
    /// inside the wedge, a cell only a bounding ray crosses, a cell holding
    /// the wedge's own apex, and a cell nowhere near it.
    #[test]
    fn cone_overlap_cases() {
        let start = 0.0;
        let end = std::f64::consts::FRAC_PI_2;

        // A corner inside the cone: the cell sits squarely in the wedge.
        assert!(arc_cone_overlaps_cell(
            DVec2::ZERO,
            start,
            end,
            DVec2::new(5.0, 5.0),
            2.0
        ));

        // Crossed by one bounding ray only: a hairline wedge (89-91 deg)
        // pointing up from an apex below the cell puts the cell's own
        // centre in the cone while every corner falls just outside either
        // side of it.
        let apex = DVec2::new(0.0, -10.0);
        let narrow_start = 89f64.to_radians();
        let narrow_end = 91f64.to_radians();
        assert!(arc_cone_overlaps_cell(
            apex,
            narrow_start,
            narrow_end,
            DVec2::ZERO,
            2.0
        ));

        // The wedge's own apex inside the cell: covered regardless of angle.
        assert!(arc_cone_overlaps_cell(
            DVec2::new(0.2, 0.3),
            start,
            end,
            DVec2::ZERO,
            5.0
        ));

        // Nowhere near it: the cell sits in the opposite quadrant.
        assert!(!arc_cone_overlaps_cell(
            DVec2::ZERO,
            start,
            end,
            DVec2::new(-10.0, -10.0),
            1.0
        ));
    }

    /// The harness decagon as the shape demo builds it: centre (0.5, 0.5)
    /// world units, 10 points on a 300 m circle with `y` flipped, inside
    /// align, adjusting fit. Every corner's cone is sampled at 0.25 m out to
    /// two texels from the rim, at every brush the dial can reach, at every
    /// count in `BAKE_SWEEP_COUNTS` — the tolerance is asserted only at
    /// `BAKE_TEXELS_ACROSS`, the rest print so the choice is measured.
    #[test]
    fn the_harness_decagon_reads_every_corner_within_tolerance() {
        let centre = DVec2::new(0.5, 0.5);
        let world_per_m = world_units_per_metre(world_y_to_lat(centre.y));
        let points = 10;
        let radius_m = 300.0;
        let ring: Vec<[f64; 2]> = (0..points)
            .map(|i| {
                let a = i as f64 * TAU / points as f64;
                [
                    centre.x + radius_m * a.cos() * world_per_m,
                    centre.y - radius_m * a.sin() * world_per_m,
                ]
            })
            .collect();
        let step = 0.25 * world_per_m;

        for &count in &BAKE_SWEEP_COUNTS {
            let mut worst_for_count = 0.0f64;
            let mut brush_m = 2.0;
            while brush_m <= 70.0 + 1e-9 {
                let hull = hull_with(ring.clone(), brush_m * world_per_m);
                let (pieces, elements) = resolve(&hull);
                let grid = bake(&pieces, &elements, count).expect("the decagon bakes");
                let reach = 2.0 * grid.texel;

                for &[vx, vy] in &ring {
                    let vertex = DVec2::new(vx, vy);
                    let inward = (centre - vertex).normalize();
                    let mut t = 0.0;
                    while t <= reach + 1e-9 {
                        let p = vertex + inward * t;
                        let analytic = analytic_distance(p, &pieces, &elements);
                        let got = candidate_distance(&grid, p);
                        let error_m = (got - analytic).abs() / world_per_m;
                        worst_for_count = worst_for_count.max(error_m);
                        if count == BAKE_TEXELS_ACROSS {
                            assert!(
                                error_m <= BAKE_RIM_TOLERANCE_M,
                                "brush {brush_m}: corner {vertex} at t={t}: read {got}, \
                                 analytic {analytic}, error {error_m} m exceeds \
                                 {BAKE_RIM_TOLERANCE_M} m"
                            );
                        }
                        t += step;
                    }
                }
                brush_m += 2.0;
            }
            println!("texels across {count:>3}: worst rim error {worst_for_count:.4} m");
        }
    }

    /// Every leaf texel whose cell overlaps exactly one cone stores that
    /// arc's index: the property the read relies on to serve every pixel
    /// near a corner from a single candidate, checked directly against the
    /// stored channel.
    #[test]
    fn a_single_cone_leaf_names_that_arc() {
        let mut single_cone = 0;
        for hull in sweep_hulls() {
            let (_, elements) = resolve(&hull);
            let Some(grid) = bake_from(&hull) else {
                continue;
            };
            let slack = half_float_slack(&grid);
            for (texel, texel_centre, size) in leaves(&grid) {
                // `cones` names elements (indices into the outline); the
                // stored channel names table slots. Compare the geometry the
                // two agree on, not the numbers.
                let cones = cones_over_cell(texel_centre, size, &elements);
                if cones.len() != 1 {
                    continue;
                }
                let OutlineElement::Arc {
                    centre: want_centre,
                    radius: want_radius,
                    start: want_start,
                    end: want_end,
                } = elements[cones[0]]
                else {
                    continue;
                };
                single_cone += 1;
                let stored = texel.arc.to_f64();
                assert!(
                    stored >= 0.0 && (stored as usize) < grid.arcs.len(),
                    "leaf at {texel_centre} overlaps one arc but stores {stored}"
                );
                let (got_centre, got_radius) = arc_in_world(&grid, &grid.arcs[stored as usize]);
                let stored_arc = grid.arcs[stored as usize];
                let want_a = DVec2::new(want_start.cos(), want_start.sin());
                let want_b = DVec2::new(want_end.cos(), want_end.sin());
                let got_a = DVec2::new(stored_arc.a[0] as f64, stored_arc.a[1] as f64);
                let got_b = DVec2::new(stored_arc.b[0] as f64, stored_arc.b[1] as f64);
                assert!(
                    got_centre.distance(DVec2::from(want_centre)) <= slack
                        && (got_radius - want_radius).abs() <= slack
                        && got_a.distance(want_a) < 1e-4
                        && got_b.distance(want_b) < 1e-4,
                    "leaf at {texel_centre} overlaps arc at {want_centre:?} r={want_radius} but \
                     stores a different one at {got_centre} r={got_radius}"
                );
            }
        }
        assert!(
            single_cone > 100,
            "the sweep has to reach single-cone leaves"
        );
    }

    /// Two corners closer together than a texel force a split: the cell
    /// can't overlap just one cone, so it recurses into children, and no
    /// leaf child overlaps more than one.
    #[test]
    fn close_corners_split_until_each_leaf_sees_one_cone() {
        let half = 200.0;
        let bevel = 15.0;
        let ring = vec![
            [-half, -half],
            [half, -half],
            [half, half - bevel],
            [half - bevel, half],
            [-half, half],
        ];
        let hull = hull_with(ring, 6.0);
        let (pieces, elements) = resolve(&hull);
        let grid = bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("the beveled square bakes");
        assert!(
            !grid.children.is_empty(),
            "two close corners in one cell have to force a split"
        );
        for (_, texel_centre, size) in leaves(&grid) {
            let cones = cones_over_cell(texel_centre, size, &elements);
            assert!(
                cones.len() <= 1,
                "leaf at {texel_centre} still overlaps {} cones",
                cones.len()
            );
        }
    }

    /// The probe sweep over every shape family (sweep rings and fits shapes
    /// alike) at each of `BAKE_SWEEP_COUNTS`: prints the worst error/depth
    /// per count, and holds only the fixed count itself (`BAKE_TEXELS_ACROSS`)
    /// to the tolerance.
    #[test]
    fn the_fixed_count_meets_the_tolerance_across_the_shape_families() {
        for &count in &BAKE_SWEEP_COUNTS {
            let mut worst = 0.0f64;
            for hull in sweep_hulls() {
                let (pieces, elements) = resolve(&hull);
                let Some(grid) = bake(&pieces, &elements, count) else {
                    continue;
                };
                let tolerance = grid.depth * BAKE_ERROR_TOLERANCE_DEPTH_FRACTION;
                let error = probe_error(&grid, &pieces, &elements);
                worst = worst.max(error / grid.depth);
                if count == BAKE_TEXELS_ACROSS {
                    assert!(
                        error <= tolerance,
                        "probe error {error} exceeds the tolerance {tolerance} (ring {:?})",
                        hull.ring
                    );
                }
            }
            println!("texels across {count:>3}: worst probe error/depth {worst:.5}");
        }
    }

    #[test]
    fn the_candidate_read_stays_inside_its_hard_bound_between_texel_centres() {
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements, BAKE_TEXELS_ACROSS) else {
                continue;
            };
            let bound = BAKE_CANDIDATE_ERROR_BOUND_TEXELS * grid.texel;
            for j in 0..grid.height {
                for i in 0..grid.width {
                    for offset in [DVec2::new(0.25, 0.75), DVec2::new(0.7, 0.35)] {
                        let p = grid.texel_centre(i, j) + offset * grid.texel;
                        let want = analytic_distance(p, &pieces, &elements);
                        let got = candidate_distance(&grid, p);
                        assert!(
                            (got - want).abs() <= bound,
                            "between centres at ({i},{j})+{offset}: {got} vs {want}, \
                             bound {bound}, ring {:?}",
                            hull.ring
                        );
                    }
                }
            }
        }
    }

    /// Where the boundary is straight the read is exact: only the half
    /// floats holding the offset stand between it and the analytic distance.
    #[test]
    fn a_straight_wall_reconstructs_exactly_at_any_depth() {
        for ring in [
            square_ring(40.0),
            vec![[0.0, 0.0], [180.0, 0.0], [180.0, 40.0], [0.0, 40.0]],
        ] {
            let hull = hull_with(ring.clone(), 6.0);
            let (pieces, elements) = resolve(&hull);
            let grid = bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("bakes");

            let exact = half_float_slack(&grid);
            assert!(
                exact < 0.05 * BAKE_CANDIDATE_ERROR_BOUND_TEXELS * grid.texel,
                "exactness has to be far tighter than the general bound"
            );

            let mut checked = 0;
            for j in 0..grid.height {
                for i in 0..grid.width {
                    for offset in [
                        DVec2::ZERO,
                        DVec2::new(0.25, 0.75),
                        DVec2::new(0.7, 0.35),
                        DVec2::splat(0.5),
                    ] {
                        let p = grid.texel_centre(i, j) + offset * grid.texel;
                        // Only where every candidate sees the same kind of
                        // wall: a rounded corner is second-order by design.
                        if !flat_all_round(&grid, p, &elements) {
                            continue;
                        }
                        checked += 1;
                        let want = analytic_distance(p, &pieces, &elements);
                        let got = candidate_distance(&grid, p);
                        assert!(
                            (got - want).abs() <= exact,
                            "flat wall at ({i},{j})+{offset}: {got} vs {want}, \
                             slack {exact}, ring {ring:?}"
                        );
                    }
                }
            }
            assert!(checked > 100, "the sweep has to reach flat wall points");
        }
    }

    /// What a stored footpoint's rounding costs the read: f16 keeps 11
    /// mantissa bits, so a stored offset is that fraction off, and a
    /// candidate's lever arm reaches a few texels.
    fn half_float_slack(grid: &BakeGrid) -> f64 {
        32.0 * 2f64.powi(-11) * grid.texel
    }

    /// The same ring scaled by 10 and by 0.1 bakes to the same grid
    /// dimensions and reads the same depth at corresponding points. The read
    /// is compared rather than the raw channels: where two boundary elements
    /// are equally near, either may be named without the depth changing.
    #[test]
    fn bake_size_is_independent_of_the_shapes_metre_scale() {
        let ring = [[-50.0, -30.0], [50.0, -30.0], [50.0, 30.0], [-50.0, 30.0]];
        let brush = 6.0;
        let scales = [10.0, 1.0, 0.1];
        let grids: Vec<BakeGrid> = scales
            .iter()
            .map(|&scale| {
                let scaled_ring: Vec<[f64; 2]> =
                    ring.iter().map(|&[x, y]| [x * scale, y * scale]).collect();
                let hull = hull_with(scaled_ring, brush * scale);
                let (pieces, elements) = resolve(&hull);
                bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("scaled rectangle bakes")
            })
            .collect();

        let base = &grids[1];
        let bound = BAKE_CANDIDATE_ERROR_BOUND_TEXELS * base.texel / base.depth;
        let probes = probe_points(base);
        for (&scale, grid) in scales.iter().zip(&grids) {
            assert_eq!(
                (grid.width, grid.height),
                (base.width, base.height),
                "scale {scale}: grid dimensions must not depend on size"
            );
            assert_eq!(
                grid.arcs.len(),
                base.arcs.len(),
                "scale {scale}: same corner count"
            );
            for &p in &probes {
                let base_depth = candidate_depth(base, p);
                let scaled_depth = candidate_depth(grid, p * scale);
                assert!(
                    (base_depth - scaled_depth).abs() <= bound,
                    "scale {scale}: reconstructed depth at {p} drifted: base {base_depth}, \
                     scaled {scaled_depth}"
                );
            }
        }
    }

    /// Every texel a read can end up on, with the centre and size it was
    /// stored against: the grid's own texels, and the children under every
    /// split one.
    fn leaves(grid: &BakeGrid) -> Vec<(BakeTexel, DVec2, f64)> {
        let mut stack: Vec<(BakeTexel, DVec2, f64)> = (0..grid.height)
            .flat_map(|j| (0..grid.width).map(move |i| (i, j)))
            .map(|(i, j)| (grid.value(i, j), grid.texel_centre(i, j), grid.texel))
            .collect();
        let mut out = Vec::new();
        while let Some((texel, centre, size)) = stack.pop() {
            match texel.split_block() {
                Some(block) => {
                    for (k, child) in grid.children[block].iter().enumerate() {
                        stack.push((*child, centre + child_offset(k) * size, size * 0.5));
                    }
                }
                None => out.push((texel, centre, size)),
            }
        }
        out
    }

    /// Sub-texel grid offsets each axis is swept over when the phase must not
    /// matter.
    const GRID_PHASE_STEPS: u32 = 4;

    /// How far apart two corners of one bake may read, as a fraction of the
    /// tolerance: refinement is what stops the grid's phase deciding which
    /// corners come out right.
    const CORNER_SPREAD_FRACTION: f64 = 0.5;

    /// Child blocks one rounded corner may account for.
    const SPLIT_BLOCKS_PER_CORNER: usize = 12;

    /// How far from a rounded corner a split texel may sit, in texels — an
    /// arc's own zone is as wide as the arc, so this scales with the brush.
    const SPLIT_CORNER_REACH_TEXELS: f64 = 6.0;

    /// The sweep at its heavy brushes only.
    fn heavy_brush_hulls() -> Vec<ShapeGeometry> {
        let heavy = &SWEEP_BRUSHES[SWEEP_BRUSHES.len() - HEAVY_BRUSHES..];
        sweep_hulls()
            .into_iter()
            .filter(|hull| heavy.contains(&hull.brush))
            .collect()
    }

    /// The arc index every texel reading `p` agrees on, when they agree and
    /// `p`'s own nearest boundary point is on a rounded corner too — the
    /// points where the corner, not a neighbouring edge, is the whole story.
    fn arc_all_round(grid: &BakeGrid, p: DVec2, elements: &[OutlineElement]) -> Option<usize> {
        let (i0, i1, j0, j1) = surrounding_texels(grid, p);
        let mut agreed: Option<usize> = None;
        for (i, j) in [(i0, j0), (i1, j0), (i0, j1), (i1, j1)] {
            let stored = resolved_texel(grid, i, j, p).0.arc.to_f64();
            if stored < 0.0 || *agreed.get_or_insert(stored as usize) != stored as usize {
                return None;
            }
        }
        let (_, element) = outline_closest_indexed(p, elements);
        matches!(elements[element], OutlineElement::Arc { .. }).then_some(agreed?)
    }

    /// One arc record's centre and radius back in the grid's own frame.
    fn arc_in_world(grid: &BakeGrid, arc: &BakeArc) -> (DVec2, f64) {
        (
            grid.origin + DVec2::new(arc.centre[0] as f64, arc.centre[1] as f64) * grid.texel,
            arc.radius as f64 * grid.texel,
        )
    }

    /// Rounded corners are where a tangent-line read bends away from the
    /// truth. With the corner's own circle in the table the read lands on the
    /// analytic distance along every corner's bisector, to within one
    /// cap-level cell where two corners' cones overlap.
    #[test]
    fn a_rounded_corner_reads_its_circle_not_a_tangent_line() {
        let mut checked = 0;
        for hull in heavy_brush_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements, BAKE_TEXELS_ACROSS) else {
                continue;
            };
            // Where two cones overlap, a cell at the split cap names one arc
            // for pixels the other serves; the miss is bounded by that cell.
            let cap_cell = grid.texel / 2f64.powi(BAKE_SPLIT_MAX_LEVELS as i32);
            let slack = half_float_slack(&grid) + cap_cell;

            let mut probes = probe_points(&grid);
            for arc in &grid.arcs {
                let (centre, radius) = arc_in_world(&grid, arc);
                let (a, b) = (
                    DVec2::new(arc.a[0] as f64, arc.a[1] as f64),
                    DVec2::new(arc.b[0] as f64, arc.b[1] as f64),
                );
                let mid = if arc.reflex > 0.0 { -(a + b) } else { a + b };
                let dir = mid.normalize();
                let steps = 200;
                probes.extend(
                    (0..=steps)
                        .map(|step| centre + dir * radius * 1.3 * (step as f64 / steps as f64)),
                );
            }

            for p in probes {
                if arc_all_round(&grid, p, &elements).is_none() {
                    continue;
                }
                checked += 1;
                let want = analytic_distance(p, &pieces, &elements);
                let got = candidate_distance(&grid, p);
                assert!(
                    (got - want).abs() <= slack,
                    "corner point {p}: {got} vs {want}, slack {slack}, ring {:?}",
                    hull.ring
                );
            }
        }
        assert!(checked > 100, "the sweep has to reach corner points");
    }

    /// What makes the minimum safe: no single candidate reads shallower than
    /// the truth — to half-float slack for a texel holding its own footpoint,
    /// to the read's general bound for one the transform handed a footpoint.
    #[test]
    fn no_candidate_reads_shallower_than_the_true_depth() {
        let mut own_footpoint = 0;
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements, BAKE_TEXELS_ACROSS) else {
                continue;
            };
            let tight = half_float_slack(&grid);
            let loose = BAKE_CANDIDATE_ERROR_BOUND_TEXELS * grid.texel;
            for p in probe_points(&grid) {
                let want = analytic_distance(p, &pieces, &elements);
                if want <= 0.0 {
                    continue;
                }
                let (i0, i1, j0, j1) = surrounding_texels(&grid, p);
                for (i, j) in [(i0, j0), (i1, j0), (i0, j1), (i1, j1)] {
                    let Some(got) = candidate_support(&grid, i, j, p) else {
                        continue;
                    };
                    // A split texel answers through one of its children, so
                    // the footpoint to judge is the one the read landed on.
                    let (texel, centre, size) = resolved_texel(&grid, i, j, p);
                    let foot = texel_footpoint(&texel, centre, size);
                    let nearest = outline_closest(centre, &elements);
                    let slack = if foot.distance(nearest) <= tight {
                        own_footpoint += 1;
                        tight
                    } else {
                        loose
                    };
                    assert!(
                        got >= want - slack,
                        "candidate ({i},{j}) reads {got} under the true {want} at {p}, \
                         slack {slack}, ring {:?}",
                        hull.ring
                    );
                }
            }
        }
        assert!(
            own_footpoint > 1000,
            "the sweep has to reach texels holding their own footpoint"
        );
    }

    /// Worst gap between the read and the truth along one corner's inward
    /// bisector, as a fraction of the tolerance.
    fn corner_error(
        grid: &BakeGrid,
        pieces: &[Piece],
        elements: &[OutlineElement],
        corner: DVec2,
        inward: DVec2,
        reach: f64,
    ) -> f64 {
        let steps = 200;
        let tolerance = grid.depth * BAKE_ERROR_TOLERANCE_DEPTH_FRACTION;
        (1..=steps)
            .map(|step| corner + inward * reach * (step as f64 / steps as f64))
            .filter_map(|p| {
                let want = analytic_distance(p, pieces, elements);
                (want > 0.0).then(|| (candidate_distance(grid, p) - want).abs())
            })
            .fold(0.0, f64::max)
            / tolerance
    }

    /// Without refinement, where the grid falls decides which corners a texel
    /// centre lands in. With it, the same hexagon across a lattice of
    /// sub-texel grid phases reads every corner inside the tolerance, alike.
    #[test]
    fn the_grids_phase_stops_deciding_which_corners_come_out_right() {
        let (_, ring) = fits_rings()
            .into_iter()
            .find(|(name, _)| *name == "hexagon")
            .expect("the fits family has a hexagon");
        let brush = SWEEP_BRUSHES[SWEEP_BRUSHES.len() - 1];
        let hull = hull_with(ring.clone(), brush);
        let (pieces, elements) = resolve(&hull);
        let base = bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("the hexagon bakes");
        let centroid: DVec2 = ring
            .iter()
            .fold(DVec2::ZERO, |acc, &[x, y]| acc + DVec2::new(x, y))
            / ring.len() as f64;

        for row in 0..GRID_PHASE_STEPS {
            for column in 0..GRID_PHASE_STEPS {
                let phase =
                    DVec2::new(column as f64, row as f64) * base.texel / GRID_PHASE_STEPS as f64;
                // One more texel each way, so the shifted grid still covers
                // everything the unshifted one did.
                let grid = bake_at(
                    &pieces,
                    &elements,
                    base.origin - phase,
                    base.texel,
                    base.width + 1,
                    base.height + 1,
                    base.depth,
                    true,
                );
                let errors: Vec<f64> = ring
                    .iter()
                    .map(|&[x, y]| {
                        let corner = DVec2::new(x, y);
                        let inward = (centroid - corner).normalize();
                        corner_error(&grid, &pieces, &elements, corner, inward, 2.0 * brush)
                    })
                    .collect();
                let worst = errors.iter().copied().fold(0.0, f64::max);
                let best = errors.iter().copied().fold(f64::INFINITY, f64::min);
                assert!(
                    worst <= 1.0,
                    "phase {phase}: a corner reads {worst} of the tolerance out"
                );
                assert!(
                    worst - best <= CORNER_SPREAD_FRACTION,
                    "phase {phase}: corners disagree by {} of the tolerance",
                    worst - best
                );
            }
        }
    }

    /// The sharpest corner in the sweep is the one a texel centre is least
    /// likely to land inside. Refinement puts it in the table, and the read
    /// along its bisector follows the corner's own circle.
    #[test]
    fn the_sharpest_corner_reaches_the_table_at_every_brush() {
        let (_, ring) = fits_rings()
            .into_iter()
            .find(|(name, _)| *name == "mixed")
            .expect("the fits family has the mixed kite");
        // The kite's apex sits at its first vertex, on the axis of symmetry.
        let apex = DVec2::new(ring[0][0], ring[0][1]);
        for &brush in &SWEEP_BRUSHES {
            let hull = hull_with(ring.clone(), brush);
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements, BAKE_TEXELS_ACROSS) else {
                continue;
            };
            let named = grid.arcs.iter().any(|arc| {
                let (centre, _) = arc_in_world(&grid, arc);
                centre.distance(apex) <= 1.5 * brush
            });
            assert!(named, "brush {brush}: the apex corner is not in the table");
            let error = corner_error(
                &grid,
                &pieces,
                &elements,
                apex,
                DVec2::new(0.0, 1.0),
                3.0 * brush,
            );
            assert!(
                error <= 1.0,
                "brush {brush}: the apex bisector reads {error} of the tolerance out"
            );
        }
    }

    /// Only a rounded corner makes children. An outline that is straight all
    /// the way round refines nowhere.
    #[test]
    fn a_shape_with_no_rounded_corners_has_no_children() {
        let points: Vec<DVec2> = square_ring(40.0).into_iter().map(DVec2::from).collect();
        let pieces = vec![Piece::Poly {
            pts: points.clone(),
            radii: vec![0.0; points.len()],
        }];
        let elements: Vec<OutlineElement> = (0..points.len())
            .map(|i| OutlineElement::Seg {
                a: points[i].to_array(),
                b: points[(i + 1) % points.len()].to_array(),
            })
            .collect();

        let grid = bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("a bare square bakes");
        assert!(grid.arcs.is_empty(), "nothing on this outline curves");
        assert!(grid.children.is_empty(), "and so nothing splits");
    }

    /// Refinement stays where the corners are: every split texel sits within
    /// a corner's own reach, and the blocks stay proportional to the corner
    /// count rather than to the grid's size.
    #[test]
    fn children_cluster_at_the_corners_and_stay_few() {
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements, BAKE_TEXELS_ACROSS) else {
                continue;
            };
            let corners: Vec<&OutlineElement> = elements
                .iter()
                .filter(|element| matches!(element, OutlineElement::Arc { .. }))
                .collect();
            assert!(
                grid.children.len() <= corners.len() * SPLIT_BLOCKS_PER_CORNER,
                "{} blocks for {} corners, ring {:?}",
                grid.children.len(),
                corners.len(),
                hull.ring
            );
            for j in 0..grid.height {
                for i in 0..grid.width {
                    if grid.value(i, j).split_block().is_none() {
                        continue;
                    }
                    let centre = grid.texel_centre(i, j);
                    let reach = corners
                        .iter()
                        .map(|corner| element_closest(centre, corner).distance(centre))
                        .fold(f64::INFINITY, f64::min);
                    assert!(
                        reach <= SPLIT_CORNER_REACH_TEXELS * grid.texel,
                        "split texel ({i},{j}) sits {} texels from any corner, ring {:?}",
                        reach / grid.texel,
                        hull.ring
                    );
                }
            }
        }
    }

    /// The descent is a loop, not a search: every block hangs off exactly one
    /// texel, and none of them sits deeper than the cap the read unrolls to.
    #[test]
    fn no_block_sits_deeper_than_the_level_cap() {
        for hull in sweep_hulls() {
            let Some(grid) = bake_from(&hull) else {
                continue;
            };
            let mut reached = vec![false; grid.children.len()];
            let mut stack: Vec<(BakeTexel, u32)> = (0..grid.height)
                .flat_map(|j| (0..grid.width).map(move |i| (i, j)))
                .map(|(i, j)| (grid.value(i, j), 0))
                .collect();
            while let Some((texel, level)) = stack.pop() {
                let Some(block) = texel.split_block() else {
                    continue;
                };
                assert!(
                    level < BAKE_SPLIT_MAX_LEVELS,
                    "a block sits at level {}, past the cap",
                    level + 1
                );
                assert!(!reached[block], "block {block} hangs off two texels");
                reached[block] = true;
                for child in grid.children[block] {
                    stack.push((child, level + 1));
                }
            }
            assert!(
                reached.iter().all(|&seen| seen),
                "a block nothing points at, ring {:?}",
                hull.ring
            );
        }
    }

    /// `SPLIT` is apart from `NO_ARC` and every table index, and a shift that
    /// re-expresses footpoints leaves a split texel exactly as it was.
    #[test]
    fn a_split_pointer_is_its_own_sentinel_and_a_shift_leaves_it_alone() {
        assert_ne!(SPLIT, NO_ARC, "the two sentinels have to be told apart");
        assert!(
            SPLIT.to_f64() < 0.0 && NO_ARC.to_f64() < 0.0,
            "no table index can read as either sentinel"
        );

        let mut split_texels = 0;
        for hull in heavy_brush_hulls() {
            let Some(grid) = bake_from(&hull) else {
                continue;
            };
            for j in 0..grid.height {
                for i in 0..grid.width {
                    let texel = grid.value(i, j);
                    let Some(block) = texel.split_block() else {
                        continue;
                    };
                    split_texels += 1;
                    assert!(block < grid.children.len(), "the pointer names a block");
                    assert_eq!(texel.foot[1], f16::ZERO, "the spare channel stays zero");
                    for shift in [DVec2::new(1.0, 0.0), DVec2::new(-1.0, 1.0)] {
                        assert_eq!(
                            texel.shifted(shift),
                            texel,
                            "a shift rewrote the pointer at ({i},{j})"
                        );
                    }
                }
            }
        }
        assert!(split_texels > 0, "the sweep has to reach split texels");
    }

    /// Past an arc's span the corner stops supporting and the straight edge
    /// it runs into takes over: the candidate reads that edge's own line.
    #[test]
    fn beyond_an_arcs_span_a_candidate_reads_the_adjoining_edge() {
        let heavy = SWEEP_BRUSHES[SWEEP_BRUSHES.len() - 1];
        let mut checked = 0;
        for (name, ring) in fits_rings() {
            let hull = hull_with(ring, heavy);
            let (pieces, elements) = resolve(&hull);
            let grid = bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("bakes");
            let slack = half_float_slack(&grid);
            let deepest = deepest_texel_centre(&grid);

            for (index, arc) in grid.arcs.iter().enumerate() {
                let Some((i, j)) = texel_naming(&grid, index) else {
                    continue;
                };
                let (centre, radius) = arc_in_world(&grid, arc);
                let (a, b) = (
                    DVec2::new(arc.a[0] as f64, arc.a[1] as f64),
                    DVec2::new(arc.b[0] as f64, arc.b[1] as f64),
                );
                // A small turn away from each end ray, back toward `a`'s
                // side and forward past `b`'s: just outside the span, so the
                // nearer endpoint is the one the edge meets.
                for (dir, turn) in [(a, -0.2f64), (b, 0.2f64)] {
                    let corner = centre + dir * radius;
                    let Some((edge_point, inward)) =
                        edge_at(&elements, corner, deepest, grid.texel)
                    else {
                        continue;
                    };
                    let (s, c) = turn.sin_cos();
                    let away = DVec2::new(dir.x * c - dir.y * s, dir.x * s + dir.y * c);
                    for reach in [0.2, 0.6, 0.95] {
                        let p = centre + away * radius * reach;
                        let want = (p - edge_point).dot(inward);
                        let got = candidate_support(&grid, i, j, p).expect("an arc texel supports");
                        assert!(
                            (got - want).abs() <= slack,
                            "{name}: past the span at {p} the candidate reads {got}, \
                             the adjoining edge {want}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(
            checked > 0,
            "the sweep has to reach arcs with straight neighbours"
        );
    }

    /// The straight element touching `corner`, as a point on its line and the
    /// unit normal pointing at `deepest` — the ink's side.
    fn edge_at(
        elements: &[OutlineElement],
        corner: DVec2,
        deepest: DVec2,
        texel: f64,
    ) -> Option<(DVec2, DVec2)> {
        for element in elements {
            let OutlineElement::Seg { a, b } = *element else {
                continue;
            };
            if element_closest(corner, element).distance(corner) > 1e-6 * texel {
                continue;
            }
            let (a, b) = (DVec2::from(a), DVec2::from(b));
            let along = (b - a).normalize();
            let normal = DVec2::new(-along.y, along.x);
            let inward = if (deepest - a).dot(normal) < 0.0 {
                -normal
            } else {
                normal
            };
            return Some((a, inward));
        }
        None
    }

    /// Centre of the grid's deepest texel — a point safely inside the ink.
    fn deepest_texel_centre(grid: &BakeGrid) -> DVec2 {
        let mut best = grid.texel_centre(0, 0);
        let mut deepest = f64::NEG_INFINITY;
        for j in 0..grid.height {
            for i in 0..grid.width {
                let depth = grid.value(i, j).depth.to_f64();
                if depth > deepest {
                    deepest = depth;
                    best = grid.texel_centre(i, j);
                }
            }
        }
        best
    }

    /// Any texel storing arc index `index`.
    fn texel_naming(grid: &BakeGrid, index: usize) -> Option<(u32, u32)> {
        (0..grid.height)
            .flat_map(|j| (0..grid.width).map(move |i| (i, j)))
            .find(|&(i, j)| grid.value(i, j).arc.to_f64() == index as f64)
    }

    /// A stored index names the corner the texel's own footpoint sits on.
    #[test]
    fn an_arc_index_names_the_corner_the_footpoint_sits_on() {
        for hull in heavy_brush_hulls() {
            let Some(grid) = bake_from(&hull) else {
                continue;
            };
            let mut on_arcs = 0;
            // Children carry indices of their own, so the walk covers every
            // texel a read can land on. A one-cone texel's footpoint lies on
            // its named arc's circle, not necessarily at the outline's
            // nearest point.
            for (texel, centre, size) in leaves(&grid) {
                let stored = texel.arc.to_f64();
                let foot = texel_footpoint(&texel, centre, size);
                if stored < 0.0 {
                    assert_eq!(stored, NO_ARC.to_f64(), "a leaf is NO_ARC or an index");
                    continue;
                }
                on_arcs += 1;
                assert!(
                    (stored as usize) < grid.arcs.len(),
                    "the texel at {centre} indexes past the arc table"
                );
                let arc = grid.arcs[stored as usize];
                let (arc_centre, radius) = arc_in_world(&grid, &arc);
                assert!(
                    (foot.distance(arc_centre) - radius).abs() <= half_float_slack(&grid),
                    "the texel at {centre} has a footpoint off the corner it names"
                );
                assert!(radius > 0.0, "a recorded corner curves around its ink");
            }
            assert!(on_arcs > 0, "a heavy brush rounds every corner");
        }
    }

    /// One hull's grid, or `None` where it has no ink to bake.
    fn bake_from(hull: &ShapeGeometry) -> Option<BakeGrid> {
        let (pieces, elements) = resolve(hull);
        bake(&pieces, &elements, BAKE_TEXELS_ACROSS)
    }

    #[test]
    fn the_arc_record_layout_is_pinned() {
        assert_eq!(
            size_of::<BakeArc>(),
            32,
            "centre (8B), radius/a/b/reflex (20B), a 16-byte multiple"
        );
        assert_eq!(size_of::<BakeArc>() % 16, 0, "a storage buffer stride");
        assert_eq!(std::mem::offset_of!(BakeArc, centre), 0);
        assert_eq!(std::mem::offset_of!(BakeArc, radius), 8);
        assert_eq!(std::mem::offset_of!(BakeArc, a), 12);
        assert_eq!(std::mem::offset_of!(BakeArc, b), 20);
        assert_eq!(std::mem::offset_of!(BakeArc, reflex), 28);
    }

    /// Signed distance to the corner computed straight from the swept angle,
    /// independent of the wedge read — the two must agree to f64 rounding.
    fn arc_value_by_sweep(centre: DVec2, radius: f64, start: f64, end: f64, p: DVec2) -> f64 {
        let from_centre = p - centre;
        let angle = from_centre.y.atan2(from_centre.x);
        let dir = if (angle - start).rem_euclid(TAU) <= end - start {
            if from_centre.length_squared() > 0.0 {
                from_centre.normalize()
            } else {
                DVec2::new(start.cos(), start.sin())
            }
        } else {
            let (a, b) = (
                DVec2::new(start.cos(), start.sin()),
                DVec2::new(end.cos(), end.sin()),
            );
            if from_centre.dot(a) >= from_centre.dot(b) {
                a
            } else {
                b
            }
        };
        radius - from_centre.dot(dir)
    }

    /// The wedge read agrees with the swept-angle read everywhere: random
    /// centres, radii and sweeps spanning both the ordinary and reflex
    /// cases, probed at random points plus each arc's own end rays and
    /// centre.
    #[test]
    fn arc_value_matches_the_swept_angle() {
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };

        for _ in 0..2000 {
            let centre = DVec2::new(next() * 200.0 - 100.0, next() * 200.0 - 100.0);
            let radius = 1.0 + next() * 50.0;
            let start = next() * TAU;
            let end = start + next() * CORNER_WRAP_LIMIT;
            let a = DVec2::new(start.cos(), start.sin());
            let b = DVec2::new(end.cos(), end.sin());
            let reflex = if end - start > PI { 1.0 } else { 0.0 };

            let mut points = vec![centre, centre + a * radius, centre + b * radius];
            for _ in 0..8 {
                let angle = next() * TAU;
                let r = next() * radius * 2.0;
                points.push(centre + DVec2::new(angle.cos(), angle.sin()) * r);
            }

            for p in points {
                let want = arc_value_by_sweep(centre, radius, start, end, p);
                let got = arc_value(centre, radius, a, b, reflex, p);
                assert!(
                    (got - want).abs() <= 1e-9,
                    "centre {centre} radius {radius} start {start} end {end} at {p}: \
                     wedge read {got} vs swept-angle read {want}"
                );
            }
        }
    }

    /// Whether `p` and all four texels it reads from take their nearest
    /// boundary point off a straight segment.
    fn flat_all_round(grid: &BakeGrid, p: DVec2, elements: &[OutlineElement]) -> bool {
        let flat = |q: DVec2| {
            let foot = outline_closest(q, elements);
            elements.iter().any(|element| match element {
                OutlineElement::Seg { .. } => {
                    element_closest(q, element).distance(foot) < 1e-9 * grid.texel.max(1.0)
                }
                OutlineElement::Arc { .. } => false,
            })
        };
        let (i0, i1, j0, j1) = surrounding_texels(grid, p);
        flat(p)
            && [(i0, j0), (i1, j0), (i0, j1), (i1, j1)]
                .into_iter()
                .all(|(i, j)| flat(grid.texel_centre(i, j)))
    }

    #[test]
    fn a_footpoint_names_a_point_on_the_outline() {
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements, BAKE_TEXELS_ACROSS) else {
                continue;
            };
            // A stored footpoint is a real boundary point, so its own
            // distance to the outline is zero up to the transform's slack.
            let slack = BAKE_CANDIDATE_ERROR_BOUND_TEXELS * grid.texel;
            for (texel, centre, size) in leaves(&grid) {
                let foot = texel_footpoint(&texel, centre, size);
                let off = outline_distance(foot, &elements);
                assert!(
                    off <= slack,
                    "the texel at {centre} has a footpoint {off} off the outline"
                );
            }
        }
    }

    #[test]
    fn the_rim_sits_at_zero_and_the_deepest_point_at_one() {
        for (name, ring) in fits_rings() {
            let hull = hull_with(ring, 8.0);
            let (pieces, elements) = resolve(&hull);
            let grid = baked(&hull);
            let slack = BAKE_CANDIDATE_ERROR_BOUND_TEXELS * grid.texel / grid.depth;

            // The depth estimate is the value 1.0 stands for, so a texel at
            // the estimate's own sample point must read 1.0.
            let deepest = depth_estimate(&pieces, &elements);
            assert!(
                (deepest - grid.depth).abs() < 1e-12,
                "{name}: the grid normalises against its own depth estimate"
            );
            let peak = grid
                .values
                .iter()
                .fold(f64::NEG_INFINITY, |acc, v| acc.max(v.depth.to_f64()));
            assert!(
                peak > 1.0 - 2.0 * slack,
                "{name}: deepest baked value {peak} should reach 1.0"
            );

            // The rim is where the sign turns: a positive texel is inked,
            // a negative one is not.
            for j in 0..grid.height {
                for i in 0..grid.width {
                    let value = grid.value(i, j).depth.to_f64();
                    if value == 0.0 {
                        continue;
                    }
                    let inked = coverage(grid.texel_centre(i, j), &pieces) > 0.0;
                    assert_eq!(
                        value > 0.0,
                        inked,
                        "{name}: texel ({i},{j}) reads {value} but inked is {inked}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_grid_covers_the_ink_bbox_plus_the_outer_pad() {
        for (name, ring) in fits_rings() {
            let hull = hull_with(ring, 5.0);
            let (pieces, _) = resolve(&hull);
            let (min, max) = bbox(&pieces).expect("ink has a bbox");
            let grid = baked(&hull);
            let pad = grid.depth * BAKE_OUTER_PAD_DEPTH_FRACTION;

            assert!(grid.origin.x <= min.x - pad + 1e-12, "{name}: left pad");
            assert!(grid.origin.y <= min.y - pad + 1e-12, "{name}: bottom pad");
            let far = grid.origin + DVec2::new(grid.width as f64, grid.height as f64) * grid.texel;
            assert!(far.x >= max.x + pad - 1e-12, "{name}: right pad");
            assert!(far.y >= max.y + pad - 1e-12, "{name}: top pad");
        }
    }

    /// Every bake holds about `BAKE_TEXELS_ACROSS` squared texels, laid out
    /// in the shape's own bbox proportions — one texel size shared by both
    /// axes, so the count stays close to `n²` regardless of aspect.
    #[test]
    fn the_grid_holds_about_the_fixed_texel_count_in_the_shapes_own_proportions() {
        let n = BAKE_TEXELS_ACROSS as f64;
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements, BAKE_TEXELS_ACROSS) else {
                continue;
            };
            assert!(
                grid.width <= ATLAS_MAX_REGION_AXIS && grid.height <= ATLAS_MAX_REGION_AXIS,
                "{}x{} must fit the atlas axis",
                grid.width,
                grid.height
            );
            // The area-based texel always gives at least n² texels (both
            // axes round up), whatever the aspect: a light, aspect-free
            // check that holds for every shape in the sweep.
            let total = grid.width as f64 * grid.height as f64;
            assert!(
                total >= n * n - 1e-6,
                "{}x{} undershoots {n}x{n}, ring {:?}",
                grid.width,
                grid.height,
                hull.ring
            );

            if grid.width == ATLAS_MAX_REGION_AXIS || grid.height == ATLAS_MAX_REGION_AXIS {
                continue; // the atlas axis ceiling coarsened it — its own test.
            }
            // Each axis is `span / texel` rounded up, so it sits at most one
            // texel over the ideal count however elongated the shape. The
            // bound is per axis because the total's rounding grows with
            // aspect ratio.
            let (min, max) = bbox(&pieces).expect("ink has a bbox");
            let depth = depth_estimate(&pieces, &elements);
            let pad = depth * BAKE_OUTER_PAD_DEPTH_FRACTION;
            let span = (max + DVec2::splat(pad)) - (min - DVec2::splat(pad));
            let ideal_texel = (span.x * span.y / (n * n)).sqrt();
            let ideal_width = span.x / ideal_texel;
            let ideal_height = span.y / ideal_texel;
            assert!(
                (grid.width as f64) < ideal_width + 1.0 + 1e-6,
                "width {} exceeds one texel over the ideal {ideal_width}, ring {:?}",
                grid.width,
                hull.ring
            );
            assert!(
                (grid.height as f64) < ideal_height + 1.0 + 1e-6,
                "height {} exceeds one texel over the ideal {ideal_height}, ring {:?}",
                grid.height,
                hull.ring
            );
        }
    }

    #[test]
    fn an_elongated_shape_spends_its_budget_along_its_long_axis() {
        // Nothing squares a grid off any more: the two axes are sized from
        // one shared texel size, so a long thin shape stays long and thin.
        for (name, ring) in fits_rings() {
            let hull = hull_with(ring, 12.0);
            let (pieces, elements) = resolve(&hull);
            let (min, max) = bbox(&pieces).expect("ink has a bbox");
            let grid = bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("bakes");
            let span = max - min;
            let aspect = span.x.max(span.y) / span.x.min(span.y);
            let grid_aspect =
                (grid.width.max(grid.height) as f64) / (grid.width.min(grid.height) as f64);
            assert!(
                grid_aspect >= aspect * 0.5,
                "{name}: span aspect {aspect:.2} but grid {}x{} is {grid_aspect:.2}",
                grid.width,
                grid.height
            );
        }
    }

    #[test]
    fn a_shape_too_wide_for_the_atlas_axis_is_coarsened_not_refined() {
        // An aspect ratio extreme enough that even area-based sizing still
        // asks for more texels than `ATLAS_MAX_REGION_AXIS` along the long
        // axis: the texel grows to fit, and the long axis pins at the cap.
        let sliver = hull_with(
            vec![
                [0.0, 0.0],
                [2_000_000.0, 0.0],
                [2_000_000.0, 10.0],
                [0.0, 10.0],
            ],
            1.0,
        );
        let (pieces, elements) = resolve(&sliver);
        let grid = bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("the sliver bakes");
        assert!(grid.height <= ATLAS_MAX_REGION_AXIS);
        assert_eq!(
            grid.width, ATLAS_MAX_REGION_AXIS,
            "the atlas axis ceiling pins the long axis"
        );
    }

    #[test]
    fn bake_content_only_moves_the_grid_not_its_values() {
        // The same form somewhere else: the grid follows, its values do not.
        // Two separate builds agree to the field's precision, not bit for
        // bit; `shape_cache` translates a built grid, which is exact.
        let ring = fits_rings()[1].1.clone();
        let here = hull_with(ring.clone(), 6.0);
        let delta = DVec2::new(1234.5, -678.25);
        let there = hull_with(
            ring.iter()
                .map(|&[x, y]| [x + delta.x, y + delta.y])
                .collect(),
            6.0,
        );

        let a = baked(&here);
        let b = baked(&there);
        assert_eq!((a.width, a.height), (b.width, b.height));
        assert!((a.depth - b.depth).abs() < 1e-9 * a.depth);
        assert!((b.origin - (a.origin + delta)).length() < 1e-6);

        let depth_slack = BAKE_CANDIDATE_ERROR_BOUND_TEXELS * a.texel / a.depth;
        for (index, (left, right)) in a.values.iter().zip(&b.values).enumerate() {
            assert!(
                (left.depth.to_f64() - right.depth.to_f64()).abs() <= depth_slack,
                "texel {index} depth: {} here, {} there",
                left.depth,
                right.depth
            );
        }

        // Two boundary points can be near enough equidistant for the builds
        // to name different footpoints, so the reconstruction is what is
        // compared, not the offset.
        let bound = BAKE_CANDIDATE_ERROR_BOUND_TEXELS * a.texel;
        for p in probe_points(&a) {
            let here = candidate_distance(&a, p);
            let there = candidate_distance(&b, p + delta);
            assert!(
                (here - there).abs() <= bound,
                "candidate read at {p}: {here} here, {there} there"
            );
        }
    }

    #[test]
    fn a_shape_without_ink_or_depth_does_not_bake() {
        let empty = hull_with(Vec::new(), 1.0);
        let (pieces, elements) = resolve(&empty);
        assert!(
            bake(&pieces, &elements, BAKE_TEXELS_ACROSS).is_none(),
            "no ring, no bake"
        );

        let flat = ShapeGeometry {
            align: HullAlign::Centre,
            ..hull_with(vec![[0.0, 0.0], [1.0, 0.0]], 0.0)
        };
        let (pieces, elements) = resolve(&flat);
        assert!(
            bake(&pieces, &elements, BAKE_TEXELS_ACROSS).is_none(),
            "a zero-brush capsule has no depth to normalise against"
        );
    }

    /// The verifier's doubling ladder over the whole sweep: the coarsest
    /// texel count each shape gets away with, and the margin the fixed count
    /// leaves it. Ignored: it prints rather than asserts.
    #[test]
    #[ignore]
    fn the_count_each_shape_family_needs() {
        let mut worst_needed = 0.0f64;
        let mut worst_margin = 0.0f64;
        println!("points  brush  fit          needed  fixed grid   fixed error/depth");
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let (Some(outcome), Some(fixed)) = (
                bake_measured(&pieces, &elements),
                bake(&pieces, &elements, BAKE_TEXELS_ACROSS),
            ) else {
                continue;
            };
            let needed = (outcome.grid.width as f64 * outcome.grid.height as f64).sqrt();
            let margin = probe_error(&fixed, &pieces, &elements) / fixed.depth;
            worst_needed = worst_needed.max(needed);
            worst_margin = worst_margin.max(margin);
            println!(
                "{:>6}  {:>5}  {:<11?} {:>6.2}  {:>4}x{:<4}   {:>17.5}",
                hull.ring.len(),
                hull.brush,
                hull.fit,
                needed,
                fixed.width,
                fixed.height,
                margin
            );
        }
        println!(
            "coarsest texels-across any shape needs: {worst_needed:.2} \
             (fixed at {BAKE_TEXELS_ACROSS}); worst error/depth at the fixed \
             count: {worst_margin:.5} against a tolerance of \
             {BAKE_ERROR_TOLERANCE_DEPTH_FRACTION}"
        );
    }

    /// Bake cost per shape, plus what the atlas and the cache end up holding.
    /// Ignored: it prints rather than asserts.
    #[test]
    #[ignore]
    fn bake_timings_and_occupancy() {
        let mut allocator = AtlasAllocator::new();
        let mut cache = ShapeCache::new();
        let mut hulls = Vec::new();

        // Fixed-density bakes beside probe-and-double bakes of the same push.
        println!("shape                 texels    texel      error/depth   micros  probing");
        for (name, ring) in fits_rings() {
            for &brush in &[2.0, 20.0] {
                let hull = hull_with(ring.clone(), brush);
                let (pieces, elements) = resolve(&hull);
                let runs = 50;
                let grid = bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("bakes");
                let start = Instant::now();
                for _ in 0..runs {
                    bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("bakes");
                }
                let micros = start.elapsed().as_secs_f64() * 1e6 / runs as f64;
                let start = Instant::now();
                for _ in 0..runs {
                    probing_bake(&pieces, &elements).expect("bakes");
                }
                let probing = start.elapsed().as_secs_f64() * 1e6 / runs as f64;
                let error = probe_error(&grid, &pieces, &elements);
                println!(
                    "{:<18} {:>4}x{:<4} {:>9.3} {:>13.5} {:>8.0} {:>9.0}",
                    format!("{name} brush {brush}"),
                    grid.width,
                    grid.height,
                    grid.texel,
                    error / grid.depth,
                    micros,
                    probing
                );
                hulls.push(hull);
            }
        }

        cache.settle(&hulls, &mut allocator);
        let atlas = allocator.occupancy();
        let stats = cache.stats();
        println!(
            "atlas: {} regions, {} content texels, {} slot texels, {} capacity ({:.3}% slotted)",
            atlas.regions,
            atlas.content_texels,
            atlas.slot_texels,
            atlas.capacity_texels,
            100.0 * atlas.slot_texels as f64 / atlas.capacity_texels as f64
        );
        println!(
            "cache: {} shapes, {} grid texels",
            stats.shapes, stats.grid_texels
        );
    }

    /// Five reads of one shape side by side, for the shapes whose corners
    /// strain a grid most. Panels left to right: dot read (nearest footpoint,
    /// no direction), bilinear (the depth channel interpolated, at its own
    /// density so a scalar field gets a fair showing), perpendicular with the
    /// arc table off (tangent lines only), perpendicular as it ships,
    /// analytic (the truth). Ignored: it writes images to look at.
    #[test]
    #[ignore]
    fn the_reads_render_beside_the_analytic_field() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/shape_bake_comparison");
        std::fs::create_dir_all(&dir).expect("comparison directory");

        let wanted = ["sliver", "mixed", "hexagon"];
        let brush = SWEEP_BRUSHES[SWEEP_BRUSHES.len() - HEAVY_BRUSHES];
        println!(
            "panels left to right: dot | bilinear ({COMPARISON_BILINEAR_TEXELS_ACROSS} \
             texels across) | lines only | perpendicular | analytic"
        );
        println!("max depth error against the analytic panel, whole panel (inked part only)");
        println!(
            "shape        {:<22} {:<22} {:<22} perpendicular",
            "dot", "bilinear", "lines only"
        );
        for (name, ring) in fits_rings() {
            if !wanted.contains(&name) {
                continue;
            }
            let hull = hull_with(ring, brush);
            let (pieces, elements) = resolve(&hull);
            let grid = bake(&pieces, &elements, BAKE_TEXELS_ACROSS).expect("bakes");
            let plan = plan(&pieces, &elements, COMPARISON_BILINEAR_TEXELS_ACROSS)
                .expect("the bilinear panel plans");
            let fine = bake_at(
                &pieces,
                &elements,
                plan.origin,
                plan.texel,
                plan.width,
                plan.height,
                plan.depth,
                true,
            );
            let flat = bake_at(
                &pieces,
                &elements,
                grid.origin,
                grid.texel,
                grid.width,
                grid.height,
                grid.depth,
                false,
            );

            let (image, errors, inside) = comparison_image(&grid, &fine, &flat, &pieces, &elements);
            let ppm = dir.join(format!("{name}.ppm"));
            std::fs::write(&ppm, image).expect("write ppm");
            let png = to_png(&ppm);
            let cell = |whole: f64, inked: f64| format!("{whole:.5} ({inked:.5})");
            println!(
                "{name:<12} {:<22} {:<22} {:<22} {:<22} {} ({}x{} texels, bilinear {}x{})",
                cell(errors[0], inside[0]),
                cell(errors[1], inside[1]),
                cell(errors[2], inside[2]),
                cell(errors[3], inside[3]),
                png.display(),
                grid.width,
                grid.height,
                fine.width,
                fine.height
            );
        }
    }

    /// The PPM beside it as a PNG, if `ffmpeg` is on the path — the file
    /// anything but a graphics tool will open. Falls back to naming the PPM.
    fn to_png(ppm: &std::path::Path) -> std::path::PathBuf {
        let png = ppm.with_extension("png");
        let converted = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-i"])
            .arg(ppm)
            .arg(&png)
            .status()
            .is_ok_and(|status| status.success());
        if converted { png } else { ppm.to_path_buf() }
    }

    /// Pixels per side of one panel in the comparison image — far finer than
    /// any bake grid, so the reconstruction is seen between texels.
    const COMPARISON_PIXELS: u32 = 512;

    /// Pixels of black between neighbouring panels.
    const COMPARISON_GAP: u32 = 8;

    /// Texels across the bilinear panel bakes at: the count a plain scalar
    /// field needs to compete.
    const COMPARISON_BILINEAR_TEXELS_ACROSS: u32 = 64;

    /// One shape's five-panel comparison PPM and the worst normalised depth
    /// error of the first four panels against the fifth — over the whole
    /// panel, and over the inked part alone, which is all the shader keeps.
    fn comparison_image(
        grid: &BakeGrid,
        fine: &BakeGrid,
        flat: &BakeGrid,
        pieces: &[Piece],
        elements: &[OutlineElement],
    ) -> (Vec<u8>, [f64; 4], [f64; 4]) {
        let n = COMPARISON_PIXELS;
        let gap = COMPARISON_GAP;
        let panel_count = 5;
        let width = panel_count * n + (panel_count - 1) * gap;
        let span = DVec2::new(grid.width as f64, grid.height as f64) * grid.texel;
        let step = span / n as f64;
        let lines_only = without_arcs(flat);

        let mut panels = vec![vec![[0u8; 3]; (n * n) as usize]; panel_count as usize];
        let mut errors = [0.0f64; 4];
        let mut inside = [0.0f64; 4];
        for row in 0..n {
            for column in 0..n {
                let p = grid.origin
                    + DVec2::new(
                        (column as f64 + 0.5) * step.x,
                        ((n - 1 - row) as f64 + 0.5) * step.y,
                    );
                let want = analytic_distance(p, pieces, elements) / grid.depth;
                let reads = [
                    dot_candidate_distance(grid, p) / grid.depth,
                    bilinear_depth(fine, p),
                    candidate_depth(&lines_only, p),
                    candidate_depth(grid, p),
                ];
                let idx = (row * n + column) as usize;
                for (panel, read) in reads.iter().enumerate() {
                    let error = (read - want).abs();
                    errors[panel] = errors[panel].max(error);
                    if want > 0.0 {
                        inside[panel] = inside[panel].max(error);
                    }
                    panels[panel][idx] = ramp(*read);
                }
                panels[4][idx] = ramp(want);
            }
        }

        let mut out = Vec::new();
        write!(out, "P6\n{width} {n}\n255\n").expect("ppm header");
        for row in 0..n {
            for (panel, pixels) in panels.iter().enumerate() {
                if panel > 0 {
                    out.extend(std::iter::repeat_n(0u8, (gap * 3) as usize));
                }
                for column in 0..n {
                    out.extend_from_slice(&pixels[(row * n + column) as usize]);
                }
            }
        }
        (out, errors, inside)
    }

    /// The same grid with every arc index cleared, so the read is tangent
    /// lines only. Takes an unsplit bake, whose texels all carry a footpoint.
    fn without_arcs(grid: &BakeGrid) -> BakeGrid {
        BakeGrid {
            values: grid
                .values
                .iter()
                .map(|texel| BakeTexel {
                    arc: NO_ARC,
                    ..*texel
                })
                .collect(),
            arcs: Vec::new(),
            ..grid.clone()
        }
    }

    /// Probe-and-double sizing: bake coarse, probe the dot read against the
    /// analytic distance, double until the tolerance is met. The timing
    /// baseline the fixed count is measured against.
    fn probing_bake(pieces: &[Piece], elements: &[OutlineElement]) -> Option<BakeGrid> {
        let mut texels_across = 6;
        loop {
            let plan = plan(pieces, elements, texels_across)?;
            let grid = bake_at(
                pieces,
                elements,
                plan.origin,
                plan.texel,
                plan.width,
                plan.height,
                plan.depth,
                true,
            );
            let error = probe_points(&grid)
                .into_iter()
                .map(|p| {
                    (dot_candidate_distance(&grid, p) - analytic_distance(p, pieces, elements))
                        .abs()
                })
                .fold(0.0, f64::max);
            if error <= plan.depth * BAKE_ERROR_TOLERANCE_DEPTH_FRACTION || plan.limited {
                return Some(grid);
            }
            texels_across *= 2;
        }
    }

    /// The dot read: the nearest of the four surrounding footpoints, signed
    /// by which side of it the query sits. A comparison panel.
    fn dot_candidate_distance(grid: &BakeGrid, p: DVec2) -> f64 {
        let (i0, i1, j0, j1) = surrounding_texels(grid, p);
        let mut best = f64::INFINITY;
        let mut inside = false;
        for (i, j) in [(i0, j0), (i1, j0), (i0, j1), (i1, j1)] {
            let foot = grid.footpoint(i, j);
            let distance = p.distance(foot);
            if distance < best {
                best = distance;
                let stored = grid.value(i, j).depth.to_f64();
                let inward =
                    (grid.texel_centre(i, j) - foot) * if stored < 0.0 { -1.0 } else { 1.0 };
                inside = if inward.length_squared() <= 0.0 {
                    stored >= 0.0
                } else {
                    (p - foot).dot(inward) >= 0.0
                };
            }
        }
        if inside { best } else { -best }
    }

    /// The depth channel read as a plain scalar field, bilinear between
    /// texel centres. A comparison panel.
    fn bilinear_depth(grid: &BakeGrid, p: DVec2) -> f64 {
        let (i0, i1, j0, j1) = surrounding_texels(grid, p);
        let local = (p - grid.origin) / grid.texel - DVec2::splat(0.5);
        let fx = (local.x - i0 as f64).clamp(0.0, 1.0);
        let fy = (local.y - j0 as f64).clamp(0.0, 1.0);
        let at = |i: u32, j: u32| grid.value(i, j).depth.to_f64();
        let bottom = at(i0, j0) + (at(i1, j0) - at(i0, j0)) * fx;
        let top = at(i0, j1) + (at(i1, j1) - at(i0, j1)) * fx;
        bottom + (top - bottom) * fy
    }

    /// Normalised depth to colour: cool outside, warm inside, with a dark
    /// iso-ring every eighth of the depth so a bent contour shows up.
    fn ramp(depth: f64) -> [u8; 3] {
        let ring = ((depth * 8.0).fract().abs() < 0.06) && depth > 0.0;
        if ring {
            return [20, 20, 24];
        }
        if depth < 0.0 {
            let t = (-depth * 6.0).clamp(0.0, 1.0);
            [
                (40.0 * (1.0 - t)) as u8,
                0,
                (170.0 * (1.0 - t) + 40.0) as u8,
            ]
        } else {
            let t = depth.clamp(0.0, 1.0);
            [(60.0 + 195.0 * t) as u8, (30.0 + 180.0 * t) as u8, 60]
        }
    }
}

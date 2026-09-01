//! Footpoint bake: one shape's ink rasterised to its own small grid, each
//! texel holding the signed depth at its centre (0 rim, 1 deepest, negative
//! outside) and the nearest boundary point as an offset from that centre.
//! Pure CPU; `shape_atlas` places the result, `candidate_distance` is how it
//! is read back. Sized at the fixed `BAKE_TEXELS_PER_DEPTH`, which the
//! test-side `verify` module checks against the analytic distance.

use std::f64::consts::TAU;

use glam::DVec2;
use half::f16;

use super::hull_outline::{OutlineElement, Piece, outline, stroke_pieces, trace_and_brush};
use super::hull_path::trace_path;
use super::hulls::Hull;
use super::shape_atlas::ATLAS_MAX_REGION_AXIS;

/// Texels per depth every bake is sized at. Low because the perpendicular
/// read reconstructs a straight wall exactly however coarse the grid is;
/// density only buys accuracy where the boundary curves.
pub(super) const BAKE_TEXELS_PER_DEPTH: f64 = 4.0;

/// Reconstruction error the fixed density has to stay inside, as a fraction
/// of the shape's own depth — the CI verifier's pass mark.
pub(super) const BAKE_ERROR_TOLERANCE_DEPTH_FRACTION: f64 = 0.03;

/// Hard cap on one grid's total texels, whatever its aspect. Bites before the
/// atlas axis ceiling on anything squarish.
pub(super) const BAKE_TEXEL_BUDGET: u32 = 8_192;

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

/// One texel of a bake. `depth` is the signed distance at the texel's centre
/// normalised by the shape's depth; `foot` is the nearest boundary point as
/// an offset from that same centre, in texel units. Both are texel-local, so
/// moving a grid changes neither.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct BakeTexel {
    pub depth: f16,
    pub foot: [f16; 2],
}

impl BakeTexel {
    /// The texel's three stored halves plus the spare channel, in the atlas's
    /// RGBA order.
    pub fn channels(&self) -> [f16; 4] {
        [self.depth, self.foot[0], self.foot[1], f16::ZERO]
    }

    /// The same texel with its footpoint re-expressed against a centre
    /// `shift` texels away — what the atlas gutter stores when it replicates
    /// a content texel, so every atlas texel reads against its own centre.
    pub fn shifted(&self, shift: DVec2) -> Self {
        BakeTexel {
            depth: self.depth,
            foot: [
                f16::from_f64(self.foot[0].to_f64() - shift.x),
                f16::from_f64(self.foot[1].to_f64() - shift.y),
            ],
        }
    }
}

/// One shape's baked field: `values` row-major over `width` x `height` square
/// texels from `origin`, each holding a depth normalised by `depth` and a
/// footpoint offset.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct BakeGrid {
    pub width: u32,
    pub height: u32,
    pub origin: DVec2,
    pub texel: f64,
    pub depth: f64,
    pub values: Vec<BakeTexel>,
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
    pub fn footpoint(&self, i: u32, j: u32) -> DVec2 {
        let texel = self.value(i, j);
        let offset = DVec2::new(texel.foot[0].to_f64(), texel.foot[1].to_f64());
        self.texel_centre(i, j) + offset * self.texel
    }
}

/// One shape's ink as convex pieces and the loop bounding it, resolved from
/// `hull`'s own dials — one `trace_and_brush` resolution feeding both, so
/// coverage and outline can never disagree.
pub(super) fn resolve(hull: &Hull) -> (Vec<Piece>, Vec<OutlineElement>) {
    let (trace, brush) = trace_and_brush(hull);
    let path = trace_path(&hull.ring, trace);
    (
        stroke_pieces(&path, brush, hull.fit),
        outline(&path, brush, hull.fit).elements,
    )
}

/// The bbox, depth and texel size one shape bakes at, before any texels are
/// filled. `None` for a shape with no ink or no depth of its own — nothing to
/// normalise against.
fn plan(pieces: &[Piece], elements: &[OutlineElement], density: f64) -> Option<BakePlan> {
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
    let (texel, width, height, limited) = resolution(depth, span, density);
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
/// whether a ceiling coarsened it below the density asked for.
struct BakePlan {
    origin: DVec2,
    texel: f64,
    width: u32,
    height: u32,
    depth: f64,
    limited: bool,
}

/// Bakes `pieces`/`elements` (one `resolve` result) at `BAKE_TEXELS_PER_DEPTH`.
/// `None` for a shape with no ink or no depth. Every value is measured
/// against its own texel's centre, so moving a grid is a move of `origin`
/// alone — what `shape_cache` rebases on.
pub(super) fn bake(pieces: &[Piece], elements: &[OutlineElement]) -> Option<BakeGrid> {
    let plan = plan(pieces, elements, BAKE_TEXELS_PER_DEPTH)?;
    Some(bake_at(
        pieces,
        elements,
        plan.origin,
        plan.texel,
        plan.width,
        plan.height,
        plan.depth,
    ))
}

/// Texel size and grid dimensions for `density`, coarsened where the atlas
/// axis or the texel budget says so; the flag reports that coarsening. Both
/// axes share one texel size, so an elongated shape stays elongated.
fn resolution(depth: f64, span: DVec2, density: f64) -> (f64, u32, u32, bool) {
    let ideal = depth / density;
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
    let (mut width, mut height) = dims(texel);
    while width * height > BAKE_TEXEL_BUDGET {
        let over = (width as f64 * height as f64) / BAKE_TEXEL_BUDGET as f64;
        texel *= over.sqrt().max(1.0 + 1e-6);
        (width, height) = dims(texel);
    }

    (texel, width, height, texel > ideal * (1.0 + 1e-12))
}

/// One bake at a fixed resolution: mask, exact band, transform, store.
fn bake_at(
    pieces: &[Piece],
    elements: &[OutlineElement],
    origin: DVec2,
    texel: f64,
    width: u32,
    height: u32,
    depth: f64,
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
    for j in 0..h {
        for i in 0..w {
            let idx = j * w + i;
            if !needs[idx] {
                continue;
            }
            let p = centre(i, j);
            let foot = outline_closest(p, elements);
            offset[idx] = (foot - p) / texel;
            exact[idx] = p.distance(foot);
        }
    }

    propagate(&mut offset, w, h);

    let mut values = Vec::with_capacity(count);
    for idx in 0..count {
        let distance = if exact[idx].is_nan() {
            offset[idx].length() * texel
        } else {
            exact[idx]
        };
        let signed = if mask[idx] { distance } else { -distance };
        values.push(BakeTexel {
            depth: f16::from_f64(signed / depth),
            foot: [f16::from_f64(offset[idx].x), f16::from_f64(offset[idx].y)],
        });
    }

    BakeGrid {
        width,
        height,
        origin,
        texel,
        depth,
        values,
    }
}

/// The read: a bake back into a signed distance at `p`, positive inside, in
/// the grid's own units. The shape shader mirrors this exactly.
///
/// A stored offset meets the boundary at a right angle, so each of the four
/// texels around `p` names a wall: its footpoint, with the offset as normal.
/// A candidate's value is `p`'s signed perpendicular distance to that wall
/// (the texel's depth sign says which way is inward), and the four combine
/// by minimum. A straight wall gives four copies of one line, a crease the
/// min of two: both exact at any density. A rounded corner gives tangent
/// lines, which overstate depth by a second-order amount.
///
/// A texel whose offset is too short to normalise sits on the boundary
/// itself and falls back to plain distance, unsigned; any directional
/// candidate outranks it, since mixing the two bends a wall near the rim.
pub(super) fn candidate_distance(grid: &BakeGrid, p: DVec2) -> f64 {
    let local = (p - grid.origin) / grid.texel - DVec2::splat(0.5);
    let last = |n: u32| (n - 1) as i64;
    let pick = |v: f64, n: u32| -> (u32, u32) {
        let low = (v.floor() as i64).clamp(0, last(n));
        (low as u32, (low + 1).clamp(0, last(n)) as u32)
    };
    let (i0, i1) = pick(local.x, grid.width);
    let (j0, j1) = pick(local.y, grid.height);

    let mut perpendicular = f64::INFINITY;
    let mut fallback = f64::INFINITY;
    for (i, j) in [(i0, j0), (i1, j0), (i0, j1), (i1, j1)] {
        let texel = grid.value(i, j);
        let offset = DVec2::new(texel.foot[0].to_f64(), texel.foot[1].to_f64());
        let centre = grid.texel_centre(i, j);
        let foot = centre + offset * grid.texel;
        let inward_sign = if texel.depth.to_f64() < 0.0 {
            1.0
        } else {
            -1.0
        };

        if offset.length() >= BAKE_FOOTPOINT_DIRECTION_MIN_TEXELS {
            let inward = offset.normalize() * inward_sign;
            perpendicular = perpendicular.min((p - foot).dot(inward));
        } else {
            fallback = fallback.min(p.distance(foot));
        }
    }
    if perpendicular.is_finite() {
        perpendicular
    } else {
        fallback
    }
}

/// The verifier: probes the read against the analytic distance, and finds
/// the coarsest density a shape gets away with. Test-side only.
#[cfg(test)]
mod verify {
    use super::*;

    /// Texels per depth the probing loop starts from, before any doubling.
    pub(in crate::render) const BAKE_START_TEXELS_PER_DEPTH: f64 = 1.0;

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

    /// Bakes at the coarsest density meeting the tolerance, doubling from
    /// `BAKE_START_TEXELS_PER_DEPTH` — the measurement that says how low the
    /// fixed density can go.
    pub(in crate::render) fn bake_measured(
        pieces: &[Piece],
        elements: &[OutlineElement],
    ) -> Option<BakeOutcome> {
        let mut density = BAKE_START_TEXELS_PER_DEPTH;
        let mut attempts = 0;
        loop {
            let plan = plan(pieces, elements, density)?;
            let tolerance = plan.depth * BAKE_ERROR_TOLERANCE_DEPTH_FRACTION;
            let grid = bake_at(
                pieces,
                elements,
                plan.origin,
                plan.texel,
                plan.width,
                plan.height,
                plan.depth,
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
            density *= 2.0;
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
/// whole grid. Offsets are in texel units.
fn propagate(offset: &mut [DVec2], w: usize, h: usize) {
    fn relax(offset: &mut [DVec2], idx: usize, from: usize, step: DVec2) {
        let candidate = offset[from] + step;
        if candidate.length_squared() < offset[idx].length_squared() {
            offset[idx] = candidate;
        }
    }
    for j in 0..h {
        for i in 0..w {
            let idx = j * w + i;
            if i > 0 {
                relax(offset, idx, idx - 1, DVec2::new(-1.0, 0.0));
            }
            if j > 0 {
                relax(offset, idx, idx - w, DVec2::new(0.0, -1.0));
                if i > 0 {
                    relax(offset, idx, idx - w - 1, DVec2::new(-1.0, -1.0));
                }
                if i + 1 < w {
                    relax(offset, idx, idx - w + 1, DVec2::new(1.0, -1.0));
                }
            }
        }
    }
    for j in (0..h).rev() {
        for i in (0..w).rev() {
            let idx = j * w + i;
            if i + 1 < w {
                relax(offset, idx, idx + 1, DVec2::new(1.0, 0.0));
            }
            if j + 1 < h {
                relax(offset, idx, idx + w, DVec2::new(0.0, 1.0));
                if i + 1 < w {
                    relax(offset, idx, idx + w + 1, DVec2::new(1.0, 1.0));
                }
                if i > 0 {
                    relax(offset, idx, idx + w - 1, DVec2::new(-1.0, 1.0));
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
/// at or below 0 outside them all. CPU mirror of the piece union
/// `hull_fill` fills per pixel.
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
    let mut best = DVec2::ZERO;
    let mut best_sq = f64::INFINITY;
    for element in elements {
        let candidate = element_closest(p, element);
        let sq = p.distance_squared(candidate);
        if sq < best_sq {
            best_sq = sq;
            best = candidate;
        }
    }
    best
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
    use crate::render::hull_outline::HullFit;
    use crate::render::hulls::HullAlign;
    use crate::render::shape_atlas::{ATLAS_MAX_REGION_AXIS, AtlasAllocator};
    use crate::render::shape_cache::ShapeCache;
    use crate::render::shape_test_shapes::{fits_rings, hull_with, square_ring, sweep_rings};
    use std::io::Write;
    use std::time::Instant;

    fn baked(hull: &Hull) -> BakeGrid {
        let (pieces, elements) = resolve(hull);
        bake(&pieces, &elements).expect("a hull with ink and depth bakes")
    }

    /// Every hull the bake tests sweep: both ring families, brushes from
    /// hairline to heavy (wide corner arcs strain the read), both fits.
    fn sweep_hulls() -> Vec<Hull> {
        let mut rings: Vec<Vec<[f64; 2]>> = sweep_rings();
        rings.extend(fits_rings().into_iter().map(|(_, ring)| ring));
        let mut hulls = Vec::new();
        for ring in rings {
            for &brush in &[0.5, 2.0, 6.0, 12.0, 20.0] {
                for fit in [HullFit::Adjusting, HullFit::Consistent] {
                    hulls.push(Hull {
                        fit,
                        ..hull_with(ring.clone(), brush)
                    });
                }
            }
        }
        hulls
    }

    /// The probe sweep over every shape family at `BAKE_TEXELS_PER_DEPTH`
    /// itself: the fixed density is a chosen number, and this holds it to
    /// the tolerance.
    #[test]
    fn the_fixed_density_meets_the_tolerance_across_the_shape_families() {
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements) else {
                continue;
            };
            let tolerance = grid.depth * BAKE_ERROR_TOLERANCE_DEPTH_FRACTION;
            let error = probe_error(&grid, &pieces, &elements);
            assert!(
                error <= tolerance,
                "probe error {error} exceeds the tolerance {tolerance} (ring {:?})",
                hull.ring
            );
        }
    }

    #[test]
    fn the_candidate_read_stays_inside_its_hard_bound_between_texel_centres() {
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements) else {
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
            let grid = bake(&pieces, &elements).expect("bakes");

            // f16 keeps 11 mantissa bits, so a stored offset is that fraction
            // off; a candidate's lever arm reaches a few texels, which is the
            // whole slack a flat wall gets.
            let exact = 32.0 * 2f64.powi(-11) * grid.texel;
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
        let local = (p - grid.origin) / grid.texel - DVec2::splat(0.5);
        let pick = |v: f64, n: u32| {
            let low = (v.floor() as i64).clamp(0, (n - 1) as i64);
            (low as u32, (low + 1).clamp(0, (n - 1) as i64) as u32)
        };
        let (i0, i1) = pick(local.x, grid.width);
        let (j0, j1) = pick(local.y, grid.height);
        flat(p)
            && [(i0, j0), (i1, j0), (i0, j1), (i1, j1)]
                .into_iter()
                .all(|(i, j)| flat(grid.texel_centre(i, j)))
    }

    #[test]
    fn a_footpoint_names_a_point_on_the_outline() {
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements) else {
                continue;
            };
            // A stored footpoint is a real boundary point, so its own
            // distance to the outline is zero up to the transform's slack.
            let slack = BAKE_CANDIDATE_ERROR_BOUND_TEXELS * grid.texel;
            for j in 0..grid.height {
                for i in 0..grid.width {
                    let foot = grid.footpoint(i, j);
                    let off = outline_distance(foot, &elements);
                    assert!(
                        off <= slack,
                        "texel ({i},{j}) footpoint sits {off} off the outline"
                    );
                }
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

    #[test]
    fn every_bake_sits_at_the_fixed_density_or_a_ceiling() {
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let Some(grid) = bake(&pieces, &elements) else {
                continue;
            };
            assert!(
                grid.width <= ATLAS_MAX_REGION_AXIS && grid.height <= ATLAS_MAX_REGION_AXIS,
                "{}x{} must fit the atlas axis",
                grid.width,
                grid.height
            );
            assert!(
                grid.width * grid.height <= BAKE_TEXEL_BUDGET,
                "{}x{} must respect the texel budget",
                grid.width,
                grid.height
            );
            // The density is fixed, so the texel is the depth divided by it —
            // coarser only where a ceiling forced it.
            let wanted = grid.depth / BAKE_TEXELS_PER_DEPTH;
            assert!(
                grid.texel >= wanted - 1e-9,
                "texel {} is finer than the fixed density asks for",
                grid.texel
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
            let grid = bake(&pieces, &elements).expect("bakes");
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
    fn a_shape_too_wide_for_the_ceilings_is_coarsened_not_refined() {
        // Span far past the budget at the fixed density: the texel grows to
        // fit, and both ceilings still hold.
        let sliver = hull_with(
            vec![[0.0, 0.0], [4000.0, 0.0], [4000.0, 10.0], [0.0, 10.0]],
            2.0,
        );
        let (pieces, elements) = resolve(&sliver);
        let grid = bake(&pieces, &elements).expect("the sliver bakes");
        assert!(grid.width <= ATLAS_MAX_REGION_AXIS);
        assert!(grid.height <= ATLAS_MAX_REGION_AXIS);
        assert!(grid.width * grid.height <= BAKE_TEXEL_BUDGET);
        assert!(
            grid.texel > grid.depth / BAKE_TEXELS_PER_DEPTH,
            "the ceilings coarsened the texel"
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
        assert!(bake(&pieces, &elements).is_none(), "no ring, no bake");

        let flat = Hull {
            align: HullAlign::Centre,
            ..hull_with(vec![[0.0, 0.0], [1.0, 0.0]], 0.0)
        };
        let (pieces, elements) = resolve(&flat);
        assert!(
            bake(&pieces, &elements).is_none(),
            "a zero-brush capsule has no depth to normalise against"
        );
    }

    /// The verifier's doubling ladder over the whole sweep: the coarsest
    /// density each shape gets away with, and the margin the fixed density
    /// leaves it. Ignored: it prints rather than asserts.
    #[test]
    #[ignore]
    fn the_density_each_shape_family_needs() {
        let mut worst_needed = 0.0f64;
        let mut worst_margin = 0.0f64;
        println!("points  brush  fit          needed  fixed grid   fixed error/depth");
        for hull in sweep_hulls() {
            let (pieces, elements) = resolve(&hull);
            let (Some(outcome), Some(fixed)) =
                (bake_measured(&pieces, &elements), bake(&pieces, &elements))
            else {
                continue;
            };
            let needed = outcome.grid.depth / outcome.grid.texel;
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
            "coarsest density any shape needs: {worst_needed:.2} \
             (fixed at {BAKE_TEXELS_PER_DEPTH}); worst error/depth at the fixed \
             density: {worst_margin:.5} against a tolerance of \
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
                let grid = bake(&pieces, &elements).expect("bakes");
                let start = Instant::now();
                for _ in 0..runs {
                    bake(&pieces, &elements).expect("bakes");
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

        cache.reconcile(&hulls, &mut allocator);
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

    /// Four reads of one bake side by side, for the shapes whose corners
    /// strain a grid most. Panels left to right: dot read (nearest footpoint,
    /// no direction), bilinear (the depth channel interpolated),
    /// perpendicular (the shipping read), analytic (the truth). Ignored: it
    /// writes images to look at.
    #[test]
    #[ignore]
    fn the_reads_render_beside_the_analytic_field() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/shape_bake_comparison");
        std::fs::create_dir_all(&dir).expect("comparison directory");

        let wanted = ["sliver", "mixed", "hexagon"];
        println!("panels left to right: dot | bilinear | perpendicular | analytic");
        println!("max depth error against the analytic panel, whole panel (inked part only)");
        println!("shape                     dot            bilinear       perpendicular");
        for (name, ring) in fits_rings() {
            if !wanted.contains(&name) {
                continue;
            }
            let hull = hull_with(ring, 12.0);
            let (pieces, elements) = resolve(&hull);
            let grid = bake(&pieces, &elements).expect("bakes");

            let (image, errors, inside) = comparison_image(&grid, &pieces, &elements);
            let ppm = dir.join(format!("{name}.ppm"));
            std::fs::write(&ppm, image).expect("write ppm");
            let png = to_png(&ppm);
            let cell = |whole: f64, inked: f64| format!("{whole:.5} ({inked:.5})");
            println!(
                "{name:<12} {:<15} {:<15} {:<15} {} ({}x{} texels)",
                cell(errors[0], inside[0]),
                cell(errors[1], inside[1]),
                cell(errors[2], inside[2]),
                png.display(),
                grid.width,
                grid.height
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

    /// One shape's four-panel comparison PPM and the worst normalised depth
    /// error of the first three panels against the fourth — over the whole
    /// panel, and over the inked part alone, which is all the shader keeps.
    fn comparison_image(
        grid: &BakeGrid,
        pieces: &[Piece],
        elements: &[OutlineElement],
    ) -> (Vec<u8>, [f64; 3], [f64; 3]) {
        let n = COMPARISON_PIXELS;
        let gap = COMPARISON_GAP;
        let width = 4 * n + 3 * gap;
        let span = DVec2::new(grid.width as f64, grid.height as f64) * grid.texel;
        let step = span / n as f64;

        let mut panels = vec![vec![[0u8; 3]; (n * n) as usize]; 4];
        let mut errors = [0.0f64; 3];
        let mut inside = [0.0f64; 3];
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
                    bilinear_depth(grid, p),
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
                panels[3][idx] = ramp(want);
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

    /// Probe-and-double sizing: bake coarse, probe the dot read against the
    /// analytic distance, double until the tolerance is met. The timing
    /// baseline the fixed density is measured against.
    fn probing_bake(pieces: &[Piece], elements: &[OutlineElement]) -> Option<BakeGrid> {
        let mut density = 6.0;
        loop {
            let plan = plan(pieces, elements, density)?;
            let grid = bake_at(
                pieces,
                elements,
                plan.origin,
                plan.texel,
                plan.width,
                plan.height,
                plan.depth,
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
            density *= 2.0;
        }
    }

    /// The dot read: the nearest of the four surrounding footpoints, signed
    /// by which side of it the query sits. A comparison panel.
    fn dot_candidate_distance(grid: &BakeGrid, p: DVec2) -> f64 {
        let (i0, i1, j0, j1) = surrounding(grid, p);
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
        let (i0, i1, j0, j1) = surrounding(grid, p);
        let local = (p - grid.origin) / grid.texel - DVec2::splat(0.5);
        let fx = (local.x - i0 as f64).clamp(0.0, 1.0);
        let fy = (local.y - j0 as f64).clamp(0.0, 1.0);
        let at = |i: u32, j: u32| grid.value(i, j).depth.to_f64();
        let bottom = at(i0, j0) + (at(i1, j0) - at(i0, j0)) * fx;
        let top = at(i0, j1) + (at(i1, j1) - at(i0, j1)) * fx;
        bottom + (top - bottom) * fy
    }

    /// The four texel indices any read of `p` draws on.
    fn surrounding(grid: &BakeGrid, p: DVec2) -> (u32, u32, u32, u32) {
        let local = (p - grid.origin) / grid.texel - DVec2::splat(0.5);
        let pick = |v: f64, n: u32| {
            let low = (v.floor() as i64).clamp(0, (n - 1) as i64);
            (low as u32, (low + 1).clamp(0, (n - 1) as i64) as u32)
        };
        let (i0, i1) = pick(local.x, grid.width);
        let (j0, j1) = pick(local.y, grid.height);
        (i0, i1, j0, j1)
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

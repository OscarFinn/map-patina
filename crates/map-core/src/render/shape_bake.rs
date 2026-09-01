//! Signed-distance bake: one shape's resolved ink rasterised to its own
//! small grid of distances — 0 on the rim, 1 at the deepest point, negative
//! outside up to the pad. Pure CPU; `shape_atlas` places the result.
//!
//! Method: an inside/outside mask from the ink's own coverage, exact
//! distances in a band around the outline, and a vector distance transform
//! carrying those seeds' sub-texel footpoints across the rest of the grid.

use std::f64::consts::TAU;

use glam::DVec2;
use half::f16;

use super::hull_outline::{OutlineElement, Piece, outline, stroke_pieces, trace_and_brush};
use super::hull_path::trace_path;
use super::hulls::Hull;

/// Texels the bake resolves a shape's own depth (rim to deepest point) into.
/// Sets the texel size; every other grid dimension follows from it.
pub(super) const BAKE_TEXELS_PER_DEPTH: f64 = 24.0;

/// Hard cap on either axis of one bake grid, in texels. A shape wide enough
/// to exceed it is baked at a coarser texel instead.
pub(super) const BAKE_RESOLUTION_CAP: u32 = 128;

/// Margin baked outside the ink's own bounding box, as a fraction of the
/// shape's depth. Near zero: packed shapes leave outside-rim reach moot.
pub(super) const BAKE_OUTER_PAD_DEPTH_FRACTION: f64 = 0.02;

/// Texels either side of the outline that carry an exact distance; the
/// distance transform fills everything beyond.
pub(super) const BAKE_EXACT_BAND_TEXELS: f64 = 3.0;

/// Stand-in for "no footpoint yet": beats any real offset, squares safely
/// in f64.
const UNREACHED: f64 = 1e9;

/// One shape's baked distance field: signed distance to the outline
/// normalised by `depth` (0 rim, 1 deepest, negative outside), `values`
/// row-major over `width` x `height` square texels from `origin`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct BakeGrid {
    pub width: u32,
    pub height: u32,
    pub origin: DVec2,
    pub texel: f64,
    pub depth: f64,
    pub values: Vec<f16>,
}

impl BakeGrid {
    /// The stored value at texel `(i, j)`, row-major.
    pub fn value(&self, i: u32, j: u32) -> f16 {
        self.values[(j * self.width + i) as usize]
    }

    /// Centre of texel `(i, j)`, in the frame `origin` is expressed in.
    pub fn texel_centre(&self, i: u32, j: u32) -> DVec2 {
        self.origin + DVec2::new(i as f64 + 0.5, j as f64 + 0.5) * self.texel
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

/// Bakes `pieces`/`outline` (the same resolution, from `resolve`) into a
/// grid of depth-normalised signed distances. `None` for a shape with no ink
/// or no depth of its own — nothing to normalise against.
///
/// The values measure the shape's own form, so moving a baked grid is a
/// move of `origin` alone — `shape_cache` rebases on exactly that.
pub(super) fn bake(pieces: &[Piece], elements: &[OutlineElement]) -> Option<BakeGrid> {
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

    let cap = BAKE_RESOLUTION_CAP as f64;
    let mut texel = depth / BAKE_TEXELS_PER_DEPTH;
    let widest = span.x.max(span.y);
    if widest / texel > cap {
        texel = widest / cap;
    }
    let width = (span.x / texel).ceil().clamp(1.0, cap) as u32;
    let height = (span.y / texel).ceil().clamp(1.0, cap) as u32;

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
        values.push(f16::from_f64(signed / depth));
    }

    Some(BakeGrid {
        width,
        height,
        origin,
        texel,
        depth,
        values,
    })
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
    use super::*;
    use crate::render::hull_outline::HullFit;
    use crate::render::hulls::HullAlign;
    use crate::render::shape_test_shapes::{fits_rings, hull_with, sweep_rings};

    /// Texels of slack allowed between a baked value and the analytic
    /// distance at the same point. The seeds carry sub-texel footpoints, so
    /// the transform's own slack is the only error left.
    const TOLERANCE_TEXELS: f64 = 1.0;

    fn baked(hull: &Hull) -> BakeGrid {
        let (pieces, elements) = resolve(hull);
        bake(&pieces, &elements).expect("a hull with ink and depth bakes")
    }

    /// The analytic answer the bake approximates: signed by the ink's own
    /// coverage, magnitude the exact distance to the outline.
    fn analytic(p: DVec2, pieces: &[Piece], elements: &[OutlineElement]) -> f64 {
        let d = outline_distance(p, elements);
        if coverage(p, pieces) > 0.0 { d } else { -d }
    }

    #[test]
    fn bake_matches_the_analytic_distance_within_texel_tolerance() {
        let mut rings: Vec<Vec<[f64; 2]>> = sweep_rings();
        rings.extend(fits_rings().into_iter().map(|(_, ring)| ring));

        for ring in rings {
            for &brush in &[0.5, 2.0, 6.0] {
                for fit in [HullFit::Adjusting, HullFit::Consistent] {
                    let hull = Hull {
                        fit,
                        ..hull_with(ring.clone(), brush)
                    };
                    let (pieces, elements) = resolve(&hull);
                    let Some(grid) = bake(&pieces, &elements) else {
                        continue;
                    };
                    let tolerance = TOLERANCE_TEXELS * grid.texel;
                    for j in 0..grid.height {
                        for i in 0..grid.width {
                            let p = grid.texel_centre(i, j);
                            let want = analytic(p, &pieces, &elements);
                            let got = grid.value(i, j).to_f64() * grid.depth;
                            assert!(
                                (got - want).abs() <= tolerance,
                                "texel ({i},{j}) baked {got} vs analytic {want}, \
                                 tolerance {tolerance}, brush {brush}, ring {ring:?}"
                            );
                        }
                    }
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
            let slack = TOLERANCE_TEXELS * grid.texel / grid.depth;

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
                .fold(f64::NEG_INFINITY, |acc, v| acc.max(v.to_f64()));
            assert!(
                peak > 1.0 - 2.0 * slack,
                "{name}: deepest baked value {peak} should reach 1.0"
            );

            // The rim is where the sign turns: a positive texel is inked,
            // a negative one is not.
            for j in 0..grid.height {
                for i in 0..grid.width {
                    let value = grid.value(i, j).to_f64();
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
    fn texel_size_follows_the_depth_rule_until_the_cap_bites() {
        // A compact shape: the depth rule alone decides the texel.
        let compact = hull_with(sweep_rings()[0].clone(), 1.0);
        let grid = baked(&compact);
        assert!(
            (grid.texel - grid.depth / BAKE_TEXELS_PER_DEPTH).abs() < 1e-12,
            "the depth rule sets the texel while the grid fits the cap"
        );
        assert!(grid.width <= BAKE_RESOLUTION_CAP && grid.height <= BAKE_RESOLUTION_CAP);

        // A long thin shape: its span over the depth rule's texel would run
        // far past the cap, so the texel grows instead.
        let sliver = hull_with(
            vec![[0.0, 0.0], [4000.0, 0.0], [4000.0, 10.0], [0.0, 10.0]],
            2.0,
        );
        let grid = baked(&sliver);
        assert!(
            grid.width <= BAKE_RESOLUTION_CAP && grid.height <= BAKE_RESOLUTION_CAP,
            "{}x{} must respect the cap",
            grid.width,
            grid.height
        );
        assert!(
            grid.texel > grid.depth / BAKE_TEXELS_PER_DEPTH,
            "the cap coarsened the texel"
        );
    }

    #[test]
    fn bake_content_only_moves_the_grid_not_its_values() {
        // The same form somewhere else: the grid follows, its values do not.
        // (The two builds re-resolve the geometry at different magnitudes,
        // so they agree to the field's own precision, not bit for bit —
        // `shape_cache` translates a built grid instead, which is exact.)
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

        let tolerance = TOLERANCE_TEXELS * a.texel / a.depth;
        for (index, (left, right)) in a.values.iter().zip(&b.values).enumerate() {
            assert!(
                (left.to_f64() - right.to_f64()).abs() <= tolerance,
                "texel {index}: {left} here, {right} there"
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
}

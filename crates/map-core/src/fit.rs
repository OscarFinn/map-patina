//! Camera fit: the pose that frames a ground box together with a set of
//! fixed-size screen boxes anchored to ground positions.
//!
//! The two behave differently under zoom -- ground shrinks as you zoom out, a
//! screen box doesn't -- so fitting `ground pixels + box pixels` is circular.
//! Each box is instead carried as a constant the solve adds at its anchor,
//! which keeps the whole thing closed form at pitch 0.

use glam::DVec2;

use crate::camera::{Camera, Insets, Pose, Viewport, lng_lat_to_world};

/// Zoom the probe camera is built at. Any value works: at pitch 0 a screen
/// offset is linear in scale, so the solve divides this back out again.
const PROBE_ZOOM: f64 = 16.0;

/// One fixed-size screen box anchored to a ground position, its
/// **bottom-middle** at that position -- a marker card sitting above its
/// cluster centroid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitCard {
    pub lng: f64,
    pub lat: f64,
    /// Logical px, centred on the anchor.
    pub width: f64,
    /// Logical px, entirely above the anchor.
    pub height: f64,
}

/// The ground box to frame, plus the layout to frame it against. Cards are
/// passed separately so the caller can hand over a borrowed slice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitRequest {
    pub min_lng: f64,
    pub min_lat: f64,
    pub max_lng: f64,
    pub max_lat: f64,
    /// Breathing room on every side, logical px. Subtracted from the solve
    /// area only, unlike `insets`, which also moves the rendered centre.
    /// Uniform on purpose: anything the content itself needs belongs in a
    /// card box, not here.
    pub padding: f64,
    /// The insets to solve against, which need not be the camera's current
    /// ones -- a caller mid-transition states the layout it is moving to.
    pub insets: Insets,
    /// Radians, as `Pose` stores them.
    pub bearing: f64,
    pub pitch: f64,
}

/// Why a fit couldn't be solved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitError {
    /// A ground box with no span on one or both axes. The caller owns its own
    /// floor policy, so this is an error rather than a silent minimum.
    DegenerateBounds,
    /// Insets plus padding leave no area to fit into.
    NoSolveArea,
    /// A single card's box, or one pair's boxes together, exceed the solve
    /// area on an axis. No zoom makes those fit, since box size is fixed.
    CardsExceedSolveArea,
    /// A non-finite or negative-where-forbidden argument.
    InvalidArgument,
    /// The solve is top-down only.
    PitchUnsupported,
}

/// One thing that has to end up inside the solve rect: a ground position
/// expressed in screen offset per unit scale, plus its fixed reach in px.
#[derive(Clone, Copy)]
struct Item {
    /// Screen offset from the usable centre, divided by scale -- so screen
    /// offset at any scale `s` is `unit * s`.
    unit: DVec2,
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
}

/// The pose framing `request`'s ground box and `cards` inside the padded,
/// inset-reduced viewport of `camera`.
///
/// A pure query: `camera` supplies the viewport and the projection to solve
/// against, and is never written to. Zoom clamps to the camera's own limits
/// and still returns Ok -- at the top of the range the view is merely wider
/// than needed, and only at the bottom can the content genuinely not fit.
pub fn camera_to_fit(
    camera: &Camera,
    request: &FitRequest,
    cards: &[FitCard],
) -> Result<Pose, FitError> {
    validate(request, cards)?;
    if request.pitch != 0.0 {
        return Err(FitError::PitchUnsupported);
    }

    let viewport = Viewport {
        insets: request.insets,
        ..camera.viewport()
    };
    let (usable_centre, solve_size, solve_centre) = solve_area(&viewport, request.padding)?;

    // Probed at the box centre so `unit` offsets stay small and symmetric;
    // the solve re-derives the real centre at the end regardless.
    let box_centre = (lng_lat_to_world(request.min_lng, request.min_lat)
        + lng_lat_to_world(request.max_lng, request.max_lat))
        * 0.5;
    let probe = Camera::new(
        Pose {
            centre: box_centre,
            zoom: PROBE_ZOOM,
            bearing: request.bearing,
            pitch: 0.0,
        },
        viewport,
    );
    let probe_scale = probe.scale();

    let items = build_items(&probe, usable_centre, probe_scale, request, cards)?;

    let scale_x = axis_scale(&items, solve_size.x, |i| i.unit.x, |i| i.left, |i| i.right)?;
    let scale_y = axis_scale(&items, solve_size.y, |i| i.unit.y, |i| i.top, |i| i.bottom)?;

    // Clamped through the camera's own rules on a scratch copy, so the result
    // can never name a zoom the camera would refuse to hold.
    let mut clamped = probe;
    clamped.set_pose(Pose {
        zoom: (scale_x.min(scale_y) / 512.0).log2(),
        ..probe.pose()
    });
    let scale = clamped.scale();

    let content_centre = content_centre(&items, scale);
    // The pose centre projects to the usable centre, but the content has to
    // land centred in the solve rect. Move the centre by the difference,
    // taken back through the probe's own inverse so no projection convention
    // is restated here.
    let shift = (usable_centre + content_centre - solve_centre) / scale;
    let centre = probe.screen_to_world(
        usable_centre.x + shift.x * probe_scale,
        usable_centre.y + shift.y * probe_scale,
    );

    Ok(Pose {
        centre,
        zoom: clamped.pose().zoom,
        bearing: request.bearing,
        pitch: 0.0,
    })
}

fn validate(request: &FitRequest, cards: &[FitCard]) -> Result<(), FitError> {
    let insets = request.insets;
    for v in [
        request.min_lng,
        request.min_lat,
        request.max_lng,
        request.max_lat,
        request.bearing,
        request.pitch,
        request.padding,
        insets.left,
        insets.top,
        insets.right,
        insets.bottom,
    ] {
        if !v.is_finite() {
            return Err(FitError::InvalidArgument);
        }
    }
    for v in [
        request.padding,
        insets.left,
        insets.top,
        insets.right,
        insets.bottom,
    ] {
        if v < 0.0 {
            return Err(FitError::InvalidArgument);
        }
    }
    for card in cards {
        if !card.lng.is_finite()
            || !card.lat.is_finite()
            || !card.width.is_finite()
            || !card.height.is_finite()
            || card.width < 0.0
            || card.height < 0.0
        {
            return Err(FitError::InvalidArgument);
        }
    }
    // Safe as a plain comparison: the finiteness sweep above already rejected
    // the NaN that would make these incomparable.
    if request.max_lng <= request.min_lng || request.max_lat <= request.min_lat {
        return Err(FitError::DegenerateBounds);
    }
    Ok(())
}

/// `(usable centre, solve size, solve centre)` in screen px. The usable rect
/// is the viewport less insets -- what the pose centre projects to the middle
/// of; the solve rect is that less padding -- what the content must fit in.
fn solve_area(viewport: &Viewport, padding: f64) -> Result<(DVec2, DVec2, DVec2), FitError> {
    let insets = viewport.insets;
    let usable_min = DVec2::new(insets.left, insets.top);
    let usable_max = DVec2::new(
        viewport.size.x - insets.right,
        viewport.size.y - insets.bottom,
    );
    if usable_max.x <= usable_min.x || usable_max.y <= usable_min.y {
        return Err(FitError::NoSolveArea);
    }

    let solve_min = usable_min + DVec2::splat(padding);
    let solve_max = usable_max - DVec2::splat(padding);
    if solve_max.x <= solve_min.x || solve_max.y <= solve_min.y {
        return Err(FitError::NoSolveArea);
    }

    Ok((
        (usable_min + usable_max) * 0.5,
        solve_max - solve_min,
        (solve_min + solve_max) * 0.5,
    ))
}

/// The ground box's four corners as zero-reach items, then one item per card
/// carrying its own box. Positions go through the probe's `world_to_screen`
/// rather than a hand-rolled projection, so bearing sign and the world-Y flip
/// stay the camera's business alone.
fn build_items(
    probe: &Camera,
    usable_centre: DVec2,
    probe_scale: f64,
    request: &FitRequest,
    cards: &[FitCard],
) -> Result<Vec<Item>, FitError> {
    let unit = |world: DVec2| -> Result<DVec2, FitError> {
        probe
            .world_to_screen(world)
            .map(|screen| (screen - usable_centre) / probe_scale)
            // Unreachable at pitch 0 -- nothing is behind a top-down camera.
            .ok_or(FitError::InvalidArgument)
    };

    let mut items = Vec::with_capacity(4 + cards.len());
    for (lng, lat) in [
        (request.min_lng, request.min_lat),
        (request.max_lng, request.min_lat),
        (request.max_lng, request.max_lat),
        (request.min_lng, request.max_lat),
    ] {
        items.push(Item {
            unit: unit(lng_lat_to_world(lng, lat))?,
            left: 0.0,
            top: 0.0,
            right: 0.0,
            bottom: 0.0,
        });
    }
    for card in cards {
        items.push(Item {
            unit: unit(lng_lat_to_world(card.lng, card.lat))?,
            left: card.width / 2.0,
            top: card.height,
            right: card.width / 2.0,
            bottom: 0.0,
        });
    }
    Ok(items)
}

/// The largest scale at which every item fits within `extent` on one axis.
///
/// For an ordered pair the span they need is `gap * scale + a's near reach +
/// b's far reach`, which must not exceed `extent`. Rearranged, each pair caps
/// the scale, and the smallest cap wins. Pairs with no gap cap nothing but
/// still have to fit on their fixed reach alone -- that check is what catches
/// a card too big for the screen at any zoom.
fn axis_scale(
    items: &[Item],
    extent: f64,
    pos: fn(&Item) -> f64,
    near: fn(&Item) -> f64,
    far: fn(&Item) -> f64,
) -> Result<f64, FitError> {
    let mut cap = f64::INFINITY;
    for a in items {
        for b in items {
            let gap = pos(b) - pos(a);
            if gap < 0.0 {
                continue;
            }
            let room = extent - near(a) - far(b);
            if room < 0.0 {
                return Err(FitError::CardsExceedSolveArea);
            }
            if gap > 0.0 {
                cap = cap.min(room / gap);
            }
        }
    }
    Ok(cap)
}

/// Centre of the content's screen bounding box at `scale`, as an offset from
/// the usable centre.
fn content_centre(items: &[Item], scale: f64) -> DVec2 {
    let mut min = DVec2::splat(f64::INFINITY);
    let mut max = DVec2::splat(f64::NEG_INFINITY);
    for item in items {
        let at = item.unit * scale;
        min.x = min.x.min(at.x - item.left);
        max.x = max.x.max(at.x + item.right);
        min.y = min.y.min(at.y - item.top);
        max.y = max.y.max(at.y + item.bottom);
    }
    (min + max) * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEW_W: f64 = 400.0;
    const VIEW_H: f64 = 800.0;

    /// Half-span of the test ground box, degrees. Sized so the fit lands well
    /// inside the camera's zoom limits at this viewport, leaving the clamp out
    /// of every test that isn't about the clamp.
    const SPAN_DEG: f64 = 0.001;

    /// Containment tolerance, px. The solve is closed form, so this only
    /// absorbs f64 rounding through the projection round trip.
    const EPS: f64 = 1e-6;

    fn camera() -> Camera {
        Camera::new(
            Pose {
                centre: lng_lat_to_world(0.0, 0.0),
                zoom: 16.0,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(VIEW_W, VIEW_H),
        )
    }

    fn request(bearing_deg: f64) -> FitRequest {
        FitRequest {
            min_lng: -SPAN_DEG,
            min_lat: -SPAN_DEG,
            max_lng: SPAN_DEG,
            max_lat: SPAN_DEG,
            padding: 0.0,
            insets: Insets::default(),
            bearing: bearing_deg.to_radians(),
            pitch: 0.0,
        }
    }

    /// A card the size the app's text marker produces: 176 wide, 56 tall plus
    /// a 32px float.
    fn text_card(lng: f64, lat: f64) -> FitCard {
        FitCard {
            lng,
            lat,
            width: 176.0,
            height: 88.0,
        }
    }

    /// The app's photo marker: 80 square plus the same float.
    fn photo_card(lng: f64, lat: f64) -> FitCard {
        FitCard {
            lng,
            lat,
            width: 80.0,
            height: 112.0,
        }
    }

    /// `(min, max)` of the rect the content has to land inside.
    fn solve_rect(request: &FitRequest) -> (DVec2, DVec2) {
        let (i, p) = (request.insets, request.padding);
        (
            DVec2::new(i.left + p, i.top + p),
            DVec2::new(VIEW_W - i.right - p, VIEW_H - i.bottom - p),
        )
    }

    /// Every item's screen rect at `pose`: the ground box's corners as points,
    /// each card as its own box with the bottom-middle on its anchor.
    fn screen_rects(request: &FitRequest, cards: &[FitCard], pose: Pose) -> Vec<(DVec2, DVec2)> {
        let fitted = Camera::new(
            pose,
            Viewport {
                insets: request.insets,
                ..camera().viewport()
            },
        );
        let mut rects = Vec::new();
        for (lng, lat) in [
            (request.min_lng, request.min_lat),
            (request.max_lng, request.min_lat),
            (request.max_lng, request.max_lat),
            (request.min_lng, request.max_lat),
        ] {
            let at = fitted.world_to_screen(lng_lat_to_world(lng, lat)).unwrap();
            rects.push((at, at));
        }
        for card in cards {
            let at = fitted
                .world_to_screen(lng_lat_to_world(card.lng, card.lat))
                .unwrap();
            rects.push((
                DVec2::new(at.x - card.width / 2.0, at.y - card.height),
                DVec2::new(at.x + card.width / 2.0, at.y),
            ));
        }
        rects
    }

    /// The content's screen bounding box at `pose`.
    fn content_bounds(request: &FitRequest, cards: &[FitCard], pose: Pose) -> (DVec2, DVec2) {
        let mut min = DVec2::splat(f64::INFINITY);
        let mut max = DVec2::splat(f64::NEG_INFINITY);
        for (lo, hi) in screen_rects(request, cards, pose) {
            min = min.min(lo);
            max = max.max(hi);
        }
        (min, max)
    }

    fn assert_all_inside(request: &FitRequest, cards: &[FitCard], pose: Pose, label: &str) {
        let (solve_min, solve_max) = solve_rect(request);
        for (lo, hi) in screen_rects(request, cards, pose) {
            assert!(
                lo.x >= solve_min.x - EPS
                    && lo.y >= solve_min.y - EPS
                    && hi.x <= solve_max.x + EPS
                    && hi.y <= solve_max.y + EPS,
                "{label}: rect {lo:?}..{hi:?} escaped {solve_min:?}..{solve_max:?}"
            );
        }
    }

    #[test]
    fn ground_box_lands_inside_the_solve_rect_at_every_bearing() {
        for bearing_deg in [0.0_f64, 37.0, 90.0, 137.0, 215.0, 315.0] {
            let request = request(bearing_deg);
            let pose = camera_to_fit(&camera(), &request, &[]).unwrap();
            assert_all_inside(&request, &[], pose, &format!("bearing {bearing_deg}"));
        }
    }

    #[test]
    fn cards_land_inside_the_solve_rect_at_every_bearing() {
        let cards = [
            text_card(-SPAN_DEG, SPAN_DEG),
            photo_card(SPAN_DEG, -SPAN_DEG),
            text_card(0.0, 0.0),
        ];
        for bearing_deg in [0.0_f64, 37.0, 90.0, 137.0, 215.0, 315.0] {
            let request = request(bearing_deg);
            let pose = camera_to_fit(&camera(), &request, &cards).unwrap();
            assert_all_inside(&request, &cards, pose, &format!("bearing {bearing_deg}"));
        }
    }

    #[test]
    fn everything_stays_inside_with_padding_and_insets_together() {
        let cards = [text_card(-SPAN_DEG, SPAN_DEG), photo_card(SPAN_DEG, 0.0)];
        let mut request = request(24.0);
        request.padding = 14.0;
        request.insets = Insets {
            top: 60.0,
            right: 10.0,
            bottom: 240.0,
            left: 10.0,
        };
        let pose = camera_to_fit(&camera(), &request, &cards).unwrap();
        assert_all_inside(&request, &cards, pose, "padding + insets");
    }

    #[test]
    fn the_fit_is_tight_on_its_binding_axis() {
        let cards = [text_card(-SPAN_DEG, SPAN_DEG)];
        let request = request(0.0);
        let pose = camera_to_fit(&camera(), &request, &cards).unwrap();

        let (solve_min, solve_max) = solve_rect(&request);
        let (min, max) = content_bounds(&request, &cards, pose);
        let slack_x = (max.x - min.x) - (solve_max.x - solve_min.x);
        let slack_y = (max.y - min.y) - (solve_max.y - solve_min.y);

        assert!(
            slack_x.abs() < EPS || slack_y.abs() < EPS,
            "neither axis is tight: slack x {slack_x}, y {slack_y}"
        );
    }

    #[test]
    fn content_is_centred_in_the_solve_rect() {
        let cards = [text_card(-SPAN_DEG, SPAN_DEG), photo_card(SPAN_DEG, 0.0)];
        let mut request = request(18.0);
        request.insets = Insets {
            top: 40.0,
            right: 0.0,
            bottom: 200.0,
            left: 0.0,
        };
        let pose = camera_to_fit(&camera(), &request, &cards).unwrap();

        let (solve_min, solve_max) = solve_rect(&request);
        let (min, max) = content_bounds(&request, &cards, pose);
        let content_mid = (min + max) * 0.5;
        let solve_mid = (solve_min + solve_max) * 0.5;
        assert!(
            (content_mid - solve_mid).length() < 1e-6,
            "content centre {content_mid:?} != solve centre {solve_mid:?}"
        );
    }

    #[test]
    fn a_bigger_card_forces_a_wider_view() {
        let request = request(0.0);
        let with_photo = camera_to_fit(&camera(), &request, &[photo_card(-SPAN_DEG, 0.0)]).unwrap();
        let with_text = camera_to_fit(&camera(), &request, &[text_card(-SPAN_DEG, 0.0)]).unwrap();

        assert!(
            with_text.zoom < with_photo.zoom,
            "the wider text card should zoom out further: text {} photo {}",
            with_text.zoom,
            with_photo.zoom
        );
    }

    #[test]
    fn which_card_sits_at_the_edge_changes_the_fit() {
        let request = request(0.0);
        let wide_at_edge = camera_to_fit(
            &camera(),
            &request,
            &[text_card(-SPAN_DEG, 0.0), photo_card(0.0, 0.0)],
        )
        .unwrap();
        let narrow_at_edge = camera_to_fit(
            &camera(),
            &request,
            &[photo_card(-SPAN_DEG, 0.0), text_card(0.0, 0.0)],
        )
        .unwrap();

        assert!(
            wide_at_edge.zoom < narrow_at_edge.zoom,
            "the wide card at the edge should need more room: edge {} middle {}",
            wide_at_edge.zoom,
            narrow_at_edge.zoom
        );
    }

    #[test]
    fn a_card_pushes_the_ground_lower_on_screen() {
        let request = request(0.0);
        let bare = camera_to_fit(&camera(), &request, &[]).unwrap();
        let carded = camera_to_fit(&camera(), &request, &[text_card(0.0, SPAN_DEG)]).unwrap();

        let ground_y = |pose: Pose| content_bounds(&request, &[], pose).0.y;
        assert!(
            ground_y(carded) > ground_y(bare),
            "reserving card space should push the ground down: bare {} carded {}",
            ground_y(bare),
            ground_y(carded)
        );
    }

    #[test]
    fn a_diagonal_box_needs_a_different_zoom_once_rotated() {
        // Deliberately non-square, so rotating it genuinely changes the extent
        // along the screen axes.
        let mut request = request(0.0);
        request.max_lng = SPAN_DEG * 4.0;
        let straight = camera_to_fit(&camera(), &request, &[]).unwrap();

        request.bearing = 45.0_f64.to_radians();
        let rotated = camera_to_fit(&camera(), &request, &[]).unwrap();

        assert!(
            (straight.zoom - rotated.zoom).abs() > 1e-6,
            "bearing should change the fit: {} vs {}",
            straight.zoom,
            rotated.zoom
        );
    }

    #[test]
    fn padding_changes_zoom_but_not_where_the_content_sits() {
        let bare_request = request(0.0);
        let bare = camera_to_fit(&camera(), &bare_request, &[]).unwrap();

        let mut padded_request = request(0.0);
        padded_request.padding = 30.0;
        let padded = camera_to_fit(&camera(), &padded_request, &[]).unwrap();

        assert!(
            padded.zoom < bare.zoom,
            "padding should zoom out: {} vs {}",
            padded.zoom,
            bare.zoom
        );
        // Symmetric padding shrinks the target without moving its centre, so
        // the camera stays put.
        assert!(
            (padded.centre - bare.centre).length() < 1e-12,
            "symmetric padding moved the centre: {:?} vs {:?}",
            padded.centre,
            bare.centre
        );
    }

    /// Insets shrink the area to fit into, so they change the zoom. They do
    /// not move the returned centre: the pose centre projects to the usable
    /// centre, and with symmetric padding the content is centred on exactly
    /// that. Where the content lands on the physical screen still shifts --
    /// the camera's own inset handling does that, not the fit.
    #[test]
    fn a_bottom_inset_zooms_out_without_moving_the_centre() {
        let bare_request = request(0.0);
        let bare = camera_to_fit(&camera(), &bare_request, &[]).unwrap();

        let mut inset_request = request(0.0);
        // Deep enough that height becomes the binding axis -- a shallower
        // inset would leave width binding and change nothing.
        inset_request.insets = Insets {
            top: 0.0,
            right: 0.0,
            bottom: VIEW_H - VIEW_W / 2.0,
            left: 0.0,
        };
        let inset = camera_to_fit(&camera(), &inset_request, &[]).unwrap();

        assert!(
            inset.zoom < bare.zoom,
            "a bottom inset should zoom out: {} vs {}",
            inset.zoom,
            bare.zoom
        );
        assert!(
            (inset.centre - bare.centre).length() < 1e-12,
            "a bottom inset should not move the centre: {:?} vs {:?}",
            inset.centre,
            bare.centre
        );
    }

    /// Padding is uniform, so the only thing that can pull the centre off the
    /// ground box is a card -- which reaches upward and not down.
    #[test]
    fn a_card_moves_the_centre_but_padding_does_not() {
        let request = request(0.0);
        let bare = camera_to_fit(&camera(), &request, &[]).unwrap();

        let mut padded_request = request;
        padded_request.padding = 40.0;
        let padded = camera_to_fit(&camera(), &padded_request, &[]).unwrap();
        assert!(
            (padded.centre - bare.centre).length() < 1e-12,
            "padding moved the centre: {:?} vs {:?}",
            padded.centre,
            bare.centre
        );

        let carded = camera_to_fit(&camera(), &request, &[text_card(0.0, SPAN_DEG)]).unwrap();
        assert!(
            (carded.centre - bare.centre).length() > 1e-12,
            "a card should move the centre: {:?} vs {:?}",
            carded.centre,
            bare.centre
        );
    }

    #[test]
    fn the_returned_pose_keeps_the_requested_bearing_and_flat_pitch() {
        let request = request(137.0);
        let pose = camera_to_fit(&camera(), &request, &[]).unwrap();
        assert_eq!(pose.bearing, request.bearing);
        assert_eq!(pose.pitch, 0.0);
    }

    #[test]
    fn a_tiny_box_clamps_to_the_zoom_ceiling_rather_than_failing() {
        let mut request = request(0.0);
        request.min_lng = -1e-9;
        request.max_lng = 1e-9;
        request.min_lat = -1e-9;
        request.max_lat = 1e-9;

        let pose = camera_to_fit(&camera(), &request, &[]).unwrap();
        let mut ceiling = camera();
        ceiling.set_pose(Pose {
            zoom: f64::MAX,
            ..ceiling.pose()
        });
        assert_eq!(pose.zoom, ceiling.pose().zoom);
    }

    #[test]
    fn a_huge_box_clamps_to_the_zoom_floor_rather_than_failing() {
        let mut request = request(0.0);
        request.min_lng = -20.0;
        request.max_lng = 20.0;
        request.min_lat = -20.0;
        request.max_lat = 20.0;

        let pose = camera_to_fit(&camera(), &request, &[]).unwrap();
        let mut floor = camera();
        floor.set_pose(Pose {
            zoom: f64::MIN,
            ..floor.pose()
        });
        assert_eq!(pose.zoom, floor.pose().zoom);
    }

    #[test]
    fn a_pitched_request_is_refused() {
        let mut request = request(0.0);
        request.pitch = 30.0_f64.to_radians();
        assert_eq!(
            camera_to_fit(&camera(), &request, &[]),
            Err(FitError::PitchUnsupported)
        );
    }

    #[test]
    fn a_box_with_no_span_is_refused() {
        let mut flat_lng = request(0.0);
        flat_lng.max_lng = flat_lng.min_lng;
        assert_eq!(
            camera_to_fit(&camera(), &flat_lng, &[]),
            Err(FitError::DegenerateBounds)
        );

        let mut flat_lat = request(0.0);
        flat_lat.max_lat = flat_lat.min_lat;
        assert_eq!(
            camera_to_fit(&camera(), &flat_lat, &[]),
            Err(FitError::DegenerateBounds)
        );

        let mut inverted = request(0.0);
        inverted.max_lng = inverted.min_lng - 1.0;
        assert_eq!(
            camera_to_fit(&camera(), &inverted, &[]),
            Err(FitError::DegenerateBounds)
        );
    }

    #[test]
    fn padding_that_eats_the_viewport_is_refused() {
        let mut request = request(0.0);
        request.padding = VIEW_W / 2.0;
        assert_eq!(
            camera_to_fit(&camera(), &request, &[]),
            Err(FitError::NoSolveArea)
        );
    }

    #[test]
    fn insets_that_eat_the_viewport_are_refused() {
        let mut request = request(0.0);
        request.insets = Insets {
            top: VIEW_H / 2.0,
            right: 0.0,
            bottom: VIEW_H / 2.0,
            left: 0.0,
        };
        assert_eq!(
            camera_to_fit(&camera(), &request, &[]),
            Err(FitError::NoSolveArea)
        );
    }

    #[test]
    fn a_card_wider_than_the_solve_area_is_refused() {
        let request = request(0.0);
        let too_wide = FitCard {
            lng: 0.0,
            lat: 0.0,
            width: VIEW_W + 1.0,
            height: 10.0,
        };
        assert_eq!(
            camera_to_fit(&camera(), &request, &[too_wide]),
            Err(FitError::CardsExceedSolveArea)
        );
    }

    #[test]
    fn a_card_taller_than_the_solve_area_is_refused() {
        let request = request(0.0);
        let too_tall = FitCard {
            lng: 0.0,
            lat: 0.0,
            width: 10.0,
            height: VIEW_H + 1.0,
        };
        assert_eq!(
            camera_to_fit(&camera(), &request, &[too_tall]),
            Err(FitError::CardsExceedSolveArea)
        );
    }

    /// Two cards that each fit can always be separated by zooming in, because
    /// a card's box is centred on its anchor: the worst pair needs
    /// `(w_a + w_b) / 2`, which can't exceed the area unless one card already
    /// does on its own. The pair check still runs -- it just never fires
    /// first for this shape of box.
    #[test]
    fn two_cards_that_each_fit_are_always_solvable() {
        let request = request(0.0);
        // Wide enough to dominate the fit, narrow enough that the solve stays
        // inside the zoom range -- a clamped fit can't promise containment.
        let width = VIEW_W * 0.375;
        let left = FitCard {
            lng: -SPAN_DEG,
            lat: 0.0,
            width,
            height: 10.0,
        };
        let right = FitCard {
            lng: SPAN_DEG,
            lat: 0.0,
            width,
            height: 10.0,
        };
        let pose = camera_to_fit(&camera(), &request, &[left, right]).unwrap();
        assert_all_inside(&request, &[left, right], pose, "two wide cards");
    }

    #[test]
    fn non_finite_and_negative_arguments_are_refused() {
        let mut nan_bounds = request(0.0);
        nan_bounds.min_lng = f64::NAN;
        assert_eq!(
            camera_to_fit(&camera(), &nan_bounds, &[]),
            Err(FitError::InvalidArgument)
        );

        let mut negative_padding = request(0.0);
        negative_padding.padding = -1.0;
        assert_eq!(
            camera_to_fit(&camera(), &negative_padding, &[]),
            Err(FitError::InvalidArgument)
        );

        let mut negative_inset = request(0.0);
        negative_inset.insets.left = -1.0;
        assert_eq!(
            camera_to_fit(&camera(), &negative_inset, &[]),
            Err(FitError::InvalidArgument)
        );

        let request = request(0.0);
        let bad_card = FitCard {
            lng: 0.0,
            lat: 0.0,
            width: -1.0,
            height: 10.0,
        };
        assert_eq!(
            camera_to_fit(&camera(), &request, &[bad_card]),
            Err(FitError::InvalidArgument)
        );
    }

    #[test]
    fn no_cards_fits_the_ground_box_alone() {
        let request = request(0.0);
        let pose = camera_to_fit(&camera(), &request, &[]).unwrap();
        assert_all_inside(&request, &[], pose, "no cards");
    }
}

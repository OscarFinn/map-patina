//! Layer/class -> paint mapping, OpenMapTiles schema. Single edit site for
//! retuning the palette and road widths.
//!
//! Draw order is exactly `FILL_DRAW_ORDER`'s / `LINE_DRAW_ORDER`'s list order
//! (back-to-front), after the background quad — nothing else encodes order, so
//! reordering a list *is* reordering the drawing. Fills draw before lines.

/// Muted placeholder colours, linear-ish sRGB floats.
pub mod colors {
    pub const LAND: [f32; 3] = [0.93, 0.91, 0.86];
    pub const WATER: [f32; 3] = [0.68, 0.78, 0.82];
    pub const PARK: [f32; 3] = [0.80, 0.87, 0.76];
    pub const BUILDING: [f32; 3] = [0.80, 0.76, 0.72];
    pub const ROAD_PATH: [f32; 3] = [0.80, 0.78, 0.74];
    pub const ROAD_MINOR: [f32; 3] = [0.94, 0.93, 0.90];
    pub const ROAD_MAJOR: [f32; 3] = [0.97, 0.89, 0.70];
    pub const ROAD_MOTORWAY: [f32; 3] = [0.93, 0.66, 0.53];
    pub const ROAD_RAIL: [f32; 3] = [0.55, 0.52, 0.52];
}

/// One fill rule: which MVT layer, optionally filtered by the feature's `class`
/// tag, and the flat colour matched features are tessellated with.
#[derive(Debug, Clone, Copy)]
pub struct FillRule {
    pub layer: &'static str,
    /// `None` matches every feature in the layer; `Some(&[...])` matches only
    /// features whose `class` tag is one of the given values.
    pub classes: Option<&'static [&'static str]>,
    pub color: [f32; 3],
}

impl FillRule {
    /// Does this rule apply to a feature in `layer` with the given `class` tag
    /// value (if any)?
    pub fn matches(&self, layer: &str, class: Option<&str>) -> bool {
        if self.layer != layer {
            return false;
        }
        match self.classes {
            None => true,
            Some(classes) => class.is_some_and(|c| classes.contains(&c)),
        }
    }
}

/// Fill draw order, back-to-front, after the background quad (always land,
/// always first — see `tessellate`).
pub const FILL_DRAW_ORDER: &[FillRule] = &[
    FillRule {
        layer: "water",
        classes: None,
        color: colors::WATER,
    },
    FillRule {
        layer: "landcover",
        classes: Some(&["wood", "grass", "forest"]),
        color: colors::PARK,
    },
    FillRule {
        layer: "landuse",
        classes: Some(&["park", "cemetery", "recreation_ground", "forest"]),
        color: colors::PARK,
    },
    FillRule {
        layer: "park",
        classes: None,
        color: colors::PARK,
    },
    FillRule {
        layer: "building",
        classes: None,
        color: colors::BUILDING,
    },
];

/// Road/rail classes the line style table covers. Doubles as the
/// `LineVertex::width_class` discriminant (`self as u32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RoadClass {
    Motorway = 0,
    Trunk = 1,
    Primary = 2,
    Secondary = 3,
    Tertiary = 4,
    Minor = 5,
    Service = 6,
    Path = 7,
    PathPedestrian = 8,
    Rail = 9,
}

impl RoadClass {
    /// `LineVertex::width_class` value for this class.
    pub fn width_class_index(self) -> u32 {
        self as u32
    }

    /// Classifies a `transportation` layer feature's `class` (and, for `path`,
    /// `subclass`) tag into a `RoadClass`, or `None` if the feature's class isn't
    /// one the style table covers.
    ///
    /// `path_pedestrian` is not an OpenMapTiles schema tag value by itself — the
    /// schema encodes it as `class = "path"` with `subclass = "pedestrian"` — so
    /// it's keyed here as that composite, matched before the plain `path` case.
    pub fn classify(class: &str, subclass: Option<&str>) -> Option<RoadClass> {
        match class {
            "motorway" => Some(RoadClass::Motorway),
            "trunk" => Some(RoadClass::Trunk),
            "primary" => Some(RoadClass::Primary),
            "secondary" => Some(RoadClass::Secondary),
            "tertiary" => Some(RoadClass::Tertiary),
            "minor" => Some(RoadClass::Minor),
            "service" => Some(RoadClass::Service),
            "rail" => Some(RoadClass::Rail),
            "path" if subclass == Some("pedestrian") => Some(RoadClass::PathPedestrian),
            "path" => Some(RoadClass::Path),
            _ => None,
        }
    }

    /// Flat line colour for this class.
    pub fn color(self) -> [f32; 3] {
        match self {
            RoadClass::Motorway | RoadClass::Trunk => colors::ROAD_MOTORWAY,
            RoadClass::Primary | RoadClass::Secondary => colors::ROAD_MAJOR,
            RoadClass::Tertiary | RoadClass::Minor | RoadClass::Service => colors::ROAD_MINOR,
            RoadClass::Path | RoadClass::PathPedestrian => colors::ROAD_PATH,
            RoadClass::Rail => colors::ROAD_RAIL,
        }
    }
}

/// Line draw order, back-to-front: rail under paths under minor roads under
/// major roads under motorways.
pub const LINE_DRAW_ORDER: &[RoadClass] = &[
    RoadClass::Rail,
    RoadClass::Path,
    RoadClass::PathPedestrian,
    RoadClass::Service,
    RoadClass::Minor,
    RoadClass::Tertiary,
    RoadClass::Secondary,
    RoadClass::Primary,
    RoadClass::Trunk,
    RoadClass::Motorway,
];

/// One zoom-width stop: at `zoom`, a road of the owning class is `px` logical
/// pixels wide.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WidthStop {
    pub zoom: f64,
    pub px: f32,
}

/// Seeded from the basemap style's own `line-width` zoom stops.
const MOTORWAY_TRUNK_STOPS: &[WidthStop] = &[
    WidthStop {
        zoom: 12.0,
        px: 3.5,
    },
    WidthStop {
        zoom: 13.0,
        px: 5.0,
    },
    WidthStop {
        zoom: 15.0,
        px: 7.0,
    },
    WidthStop {
        zoom: 16.0,
        px: 8.0,
    },
    WidthStop {
        zoom: 17.0,
        px: 9.0,
    },
];
const PRIMARY_STOPS: &[WidthStop] = &[
    WidthStop {
        zoom: 12.0,
        px: 0.75,
    },
    WidthStop {
        zoom: 13.0,
        px: 2.5,
    },
    WidthStop {
        zoom: 15.0,
        px: 6.0,
    },
    WidthStop {
        zoom: 16.0,
        px: 7.0,
    },
    WidthStop {
        zoom: 17.0,
        px: 8.0,
    },
];
/// `secondary`/`tertiary`/`minor` share one width band.
const SECONDARY_TERTIARY_MINOR_STOPS: &[WidthStop] = &[
    WidthStop {
        zoom: 13.0,
        px: 0.5,
    },
    WidthStop {
        zoom: 15.0,
        px: 3.0,
    },
    WidthStop {
        zoom: 16.0,
        px: 5.0,
    },
    WidthStop {
        zoom: 17.0,
        px: 8.0,
    },
];
const SERVICE_STOPS: &[WidthStop] = &[
    WidthStop {
        zoom: 15.0,
        px: 2.0,
    },
    WidthStop {
        zoom: 16.0,
        px: 3.0,
    },
    WidthStop {
        zoom: 17.0,
        px: 4.0,
    },
];
/// `path_pedestrian` shares `path`'s width.
const PATH_STOPS: &[WidthStop] = &[
    WidthStop {
        zoom: 15.0,
        px: 2.0,
    },
    WidthStop {
        zoom: 17.0,
        px: 4.0,
    },
];
const RAIL_STOPS: &[WidthStop] = &[
    WidthStop {
        zoom: 13.0,
        px: 0.85,
    },
    WidthStop {
        zoom: 17.0,
        px: 2.0,
    },
];

/// The zoom-width stop table for `class`. Every table above is non-empty and
/// sorted ascending by zoom.
fn stops_for(class: RoadClass) -> &'static [WidthStop] {
    match class {
        RoadClass::Motorway | RoadClass::Trunk => MOTORWAY_TRUNK_STOPS,
        RoadClass::Primary => PRIMARY_STOPS,
        RoadClass::Secondary | RoadClass::Tertiary | RoadClass::Minor => {
            SECONDARY_TERTIARY_MINOR_STOPS
        }
        RoadClass::Service => SERVICE_STOPS,
        RoadClass::Path | RoadClass::PathPedestrian => PATH_STOPS,
        RoadClass::Rail => RAIL_STOPS,
    }
}

/// Road width in logical px for `class` at `zoom`: piecewise-linear between
/// `stops_for(class)`'s stops, clamped to the end stop's value outside their
/// range. Called per frame by the render layer — width is never baked into
/// tessellated geometry (see `tiles::mesh`'s doc).
pub fn width_px(class: RoadClass, zoom: f64) -> f32 {
    let stops = stops_for(class);
    let first = stops[0];
    let last = stops[stops.len() - 1];

    if zoom <= first.zoom {
        return first.px;
    }
    if zoom >= last.zoom {
        return last.px;
    }
    for pair in stops.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if zoom >= a.zoom && zoom <= b.zoom {
            let t = (zoom - a.zoom) / (b.zoom - a.zoom);
            return a.px + (b.px - a.px) * t as f32;
        }
    }
    unreachable!("stops cover [first.zoom, last.zoom] and zoom is clamped into it above")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_pedestrian_is_keyed_by_class_and_subclass_composite() {
        assert_eq!(
            RoadClass::classify("path", Some("pedestrian")),
            Some(RoadClass::PathPedestrian)
        );
        assert_eq!(
            RoadClass::classify("path", Some("footway")),
            Some(RoadClass::Path)
        );
        assert_eq!(RoadClass::classify("path", None), Some(RoadClass::Path));
        assert_eq!(RoadClass::classify("not_a_class", None), None);
    }

    #[test]
    fn width_clamps_outside_stops_and_interpolates_between_them() {
        for &class in LINE_DRAW_ORDER {
            let stops = stops_for(class);
            let first = stops[0];
            let last = stops[stops.len() - 1];

            assert_eq!(
                width_px(class, first.zoom - 5.0),
                first.px,
                "{class:?} below range"
            );
            assert_eq!(
                width_px(class, last.zoom + 5.0),
                last.px,
                "{class:?} above range"
            );

            for pair in stops.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                let mid_zoom = (a.zoom + b.zoom) / 2.0;
                let mid_width = width_px(class, mid_zoom);
                let (lo, hi) = (a.px.min(b.px), a.px.max(b.px));
                assert!(
                    mid_width >= lo && mid_width <= hi,
                    "{class:?}: midpoint width {mid_width} outside stop range [{lo}, {hi}]"
                );
            }
        }
    }

    #[test]
    fn shared_width_bands_match_across_their_classes() {
        assert_eq!(
            width_px(RoadClass::Motorway, 16.0),
            width_px(RoadClass::Trunk, 16.0)
        );
        assert_eq!(
            width_px(RoadClass::Secondary, 16.0),
            width_px(RoadClass::Tertiary, 16.0)
        );
        assert_eq!(
            width_px(RoadClass::Secondary, 16.0),
            width_px(RoadClass::Minor, 16.0)
        );
        assert_eq!(
            width_px(RoadClass::Path, 16.0),
            width_px(RoadClass::PathPedestrian, 16.0)
        );
    }
}

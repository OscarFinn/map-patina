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

/// Line classes the style table covers: roads, rail, waterways. Doubles as the
/// `LineVertex::width_class` discriminant (`self as u32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum LineClass {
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
    Waterway = 10,
}

impl LineClass {
    /// `LineVertex::width_class` value for this class.
    pub fn width_class_index(self) -> u32 {
        self as u32
    }

    /// Classifies a `transportation` layer feature's `class` (and, for `path`,
    /// `subclass`) tag into a `LineClass`, or `None` if the feature's class isn't
    /// one the style table covers. Never returns `Waterway` — every feature in
    /// the `waterway` layer maps to it directly (see `tessellate`), unfiltered by
    /// class, so it has no tag-based classifier of its own.
    ///
    /// `path_pedestrian` is not an OpenMapTiles schema tag value by itself — the
    /// schema encodes it as `class = "path"` with `subclass = "pedestrian"` — so
    /// it's keyed here as that composite, matched before the plain `path` case.
    pub fn classify(class: &str, subclass: Option<&str>) -> Option<LineClass> {
        match class {
            "motorway" => Some(LineClass::Motorway),
            "trunk" => Some(LineClass::Trunk),
            "primary" => Some(LineClass::Primary),
            "secondary" => Some(LineClass::Secondary),
            "tertiary" => Some(LineClass::Tertiary),
            "minor" => Some(LineClass::Minor),
            "service" => Some(LineClass::Service),
            "rail" => Some(LineClass::Rail),
            "path" if subclass == Some("pedestrian") => Some(LineClass::PathPedestrian),
            "path" => Some(LineClass::Path),
            _ => None,
        }
    }

    /// Flat line colour for this class.
    pub fn color(self) -> [f32; 3] {
        match self {
            LineClass::Motorway | LineClass::Trunk => colors::ROAD_MOTORWAY,
            LineClass::Primary | LineClass::Secondary => colors::ROAD_MAJOR,
            LineClass::Tertiary | LineClass::Minor | LineClass::Service => colors::ROAD_MINOR,
            LineClass::Path | LineClass::PathPedestrian => colors::ROAD_PATH,
            LineClass::Rail => colors::ROAD_RAIL,
            LineClass::Waterway => colors::WATER,
        }
    }
}

/// Line draw order, back-to-front: waterways under rail under paths under minor
/// roads under major roads under motorways.
pub const LINE_DRAW_ORDER: &[LineClass] = &[
    LineClass::Waterway,
    LineClass::Rail,
    LineClass::Path,
    LineClass::PathPedestrian,
    LineClass::Service,
    LineClass::Minor,
    LineClass::Tertiary,
    LineClass::Secondary,
    LineClass::Primary,
    LineClass::Trunk,
    LineClass::Motorway,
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
/// Placeholder, not sourced from the basemap style like the road bands above —
/// wants hand-tuning against real waterway rendering.
const WATERWAY_STOPS: &[WidthStop] = &[
    WidthStop {
        zoom: 13.0,
        px: 1.0,
    },
    WidthStop {
        zoom: 17.0,
        px: 3.0,
    },
];

/// The zoom-width stop table for `class`. Every table above is non-empty and
/// sorted ascending by zoom.
fn stops_for(class: LineClass) -> &'static [WidthStop] {
    match class {
        LineClass::Motorway | LineClass::Trunk => MOTORWAY_TRUNK_STOPS,
        LineClass::Primary => PRIMARY_STOPS,
        LineClass::Secondary | LineClass::Tertiary | LineClass::Minor => {
            SECONDARY_TERTIARY_MINOR_STOPS
        }
        LineClass::Service => SERVICE_STOPS,
        LineClass::Path | LineClass::PathPedestrian => PATH_STOPS,
        LineClass::Rail => RAIL_STOPS,
        LineClass::Waterway => WATERWAY_STOPS,
    }
}

/// Road width in logical px for `class` at `zoom`: piecewise-linear between
/// `stops_for(class)`'s stops, clamped to the end stop's value outside their
/// range. Called per frame by the render layer — width is never baked into
/// tessellated geometry (see `tiles::mesh`'s doc).
pub fn width_px(class: LineClass, zoom: f64) -> f32 {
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
            LineClass::classify("path", Some("pedestrian")),
            Some(LineClass::PathPedestrian)
        );
        assert_eq!(
            LineClass::classify("path", Some("footway")),
            Some(LineClass::Path)
        );
        assert_eq!(LineClass::classify("path", None), Some(LineClass::Path));
        assert_eq!(LineClass::classify("not_a_class", None), None);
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
            width_px(LineClass::Motorway, 16.0),
            width_px(LineClass::Trunk, 16.0)
        );
        assert_eq!(
            width_px(LineClass::Secondary, 16.0),
            width_px(LineClass::Tertiary, 16.0)
        );
        assert_eq!(
            width_px(LineClass::Secondary, 16.0),
            width_px(LineClass::Minor, 16.0)
        );
        assert_eq!(
            width_px(LineClass::Path, 16.0),
            width_px(LineClass::PathPedestrian, 16.0)
        );
    }
}

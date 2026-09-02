//! winit `ApplicationHandler` driving `map_core::render::Engine`: window lifecycle,
//! redraw scheduling, and mouse/keyboard input translated into camera gestures.

use std::f64::consts::{PI, TAU};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use glam::DVec2;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use map_core::camera::{Camera, Pose, Viewport, world_units_per_metre, world_y_to_lat};
use map_core::inertia::Inertia;
use map_core::patina::Theme;
use map_core::render::{Engine, Hull, HullAlign, HullFit};
use map_core::tiles::{DiskTileSource, HttpTileSource};

/// Base window title — `hull_demo::cycle`'s mode suffix appends after this
/// while a hull demo is on.
const WINDOW_TITLE_BASE: &str = "Patina Map";

/// Initial window size, logical px: portrait phone aspect ratio.
const WINDOW_WIDTH: f64 = 400.0;
const WINDOW_HEIGHT: f64 = 800.0;

/// Initial zoom: matches the app's starting zoom, for direct comparison.
const INITIAL_ZOOM: f64 = 14.5;

/// Env var naming the on-disk bundled tile directory (see `DiskTileSource`),
/// falling back to `DEFAULT_TILE_DIR` — always the offline set, never cache.
const TILE_DIR_ENV: &str = "PATINA_TILE_DIR";

/// Default tile directory, relative to the process's working directory —
/// correct when launched via `cargo run -p map-desktop` from the repo root.
const DEFAULT_TILE_DIR: &str = "../patina-map-spike/tiles-data";

/// Resolves the tile directory from `TILE_DIR_ENV`, falling back to
/// `DEFAULT_TILE_DIR` if the env var is unset.
fn tile_dir() -> PathBuf {
    std::env::var(TILE_DIR_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_TILE_DIR))
}

/// MapTiler API key env var. Set -> tiles fetch over the network behind a disk
/// cache; unset -> the bundled `DiskTileSource`, offline.
const MAPTILER_KEY_ENV: &str = "MAPTILER_KEY";

/// Env var naming the network tile cache directory (see `HttpTileSource`);
/// unset falls back to `DEFAULT_CACHE_DIR`.
const CACHE_DIR_ENV: &str = "PATINA_CACHE_DIR";

/// Default cache directory, resolved the same way as `DEFAULT_TILE_DIR`.
const DEFAULT_CACHE_DIR: &str = "./.tile-cache";

/// Resolves the network tile cache directory from `CACHE_DIR_ENV`, falling
/// back to `DEFAULT_CACHE_DIR` if the env var is unset.
fn cache_dir() -> PathBuf {
    std::env::var(CACHE_DIR_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_CACHE_DIR))
}

/// Picks the tile source: `HttpTileSource` (network + disk cache) if
/// `MAPTILER_KEY_ENV` is set, else the bundled `DiskTileSource`, unchanged.
fn build_tile_source() -> Option<Box<dyn map_core::tiles::TileSource>> {
    if let Ok(key) = std::env::var(MAPTILER_KEY_ENV) {
        return Some(Box::new(HttpTileSource::new(cache_dir(), key)));
    }

    log::warn!("{MAPTILER_KEY_ENV} not set — network disabled, using the bundled tile set only");
    let dir = tile_dir();
    if dir.is_dir() {
        Some(Box::new(DiskTileSource::new(dir)))
    } else {
        log::warn!(
            "tile directory {dir:?} not found (set {TILE_DIR_ENV} to override) — \
             map renders void until tiles are available"
        );
        None
    }
}

/// Loads the palette file and applies it to `engine`: colours always;
/// `set_theme` only if the file set a `theme` line — absent means the
/// engine keeps whatever theme it already has, not a reset to default.
fn apply_loaded_palette(engine: &mut Engine) {
    let loaded = crate::palette::load();
    engine.set_palette(&loaded.colors);
    if let Some(rgb) = loaded.theme {
        engine.set_theme(Theme::from_srgb(
            rgb,
            loaded.theme_contrast.unwrap_or_default(),
        ))
    };
}

/// Right-drag behaviour: rotate unless Shift is held, then pitch.
#[derive(Clone, Copy)]
enum RightDragMode {
    Rotate,
    Pitch,
}

/// Physical px -> logical px at the given scale factor. `Camera` works in logical
/// px; winit's window/cursor coordinates are physical.
fn physical_to_logical(scale_factor: f64, physical: DVec2) -> DVec2 {
    physical / scale_factor
}

#[derive(Default)]
pub struct App {
    // Owned here rather than inside `Engine`: map-core has no winit dependency, so
    // whoever needs `request_redraw()` (us) has to hold the window itself.
    window: Option<Arc<Window>>,
    engine: Option<Engine>,
    camera: Option<Camera>,
    inertia: Option<Inertia>,
    // Fixed once at startup: converts `Instant::now()` into the monotonic
    // seconds `Inertia`/frame `dt` use — `map-core` itself stays clock-free.
    clock_origin: Option<Instant>,
    // Seconds (via `clock_origin`) as of the last `RedrawRequested`, for `dt`.
    last_frame_secs: Option<f64>,
    // Logical px throughout: `Camera` works in logical px, winit events are physical.
    drag_anchor: Option<DVec2>,
    cursor_pos: Option<DVec2>,
    pitch_from: Option<f64>,
    right_drag_mode: Option<RightDragMode>,
    rotate_pivot_from: Option<DVec2>,
    modifiers: ModifiersState,
    // `C` keybind cycle state: off -> gradient -> noise -> off (see
    // `patina_demo`).
    patina_mode: crate::patina_demo::Mode,
    // `H` keybind cycle state: off -> regular -> gallery -> fits -> off
    // (see `hull_demo`).
    hull_mode: crate::hull_demo::Mode,
    // `H`'s last title suffix, remembered so the `O` keybind can rebuild the
    // full title without erasing it (and vice versa).
    hull_suffix: String,
    // `O` keybind state: dev hull debug-outline overlay, off by default.
    hull_debug_outlines: bool,
    // The current scene's hulls as `hull_demo` built them, before any dial
    // override — what `hull_dials` are re-applied over.
    scene_hulls: Vec<Hull>,
    hull_dials: HullDials,
    // `-`/`=` keybind state: the shape bake's fixed texel count, seeded from
    // the engine's own default in `resumed`.
    bake_texels_across: u32,
}

/// `HullAlign`'s window-title name — the harness's own display concern, the
/// core type carries no strings.
fn align_name(align: HullAlign) -> &'static str {
    match align {
        HullAlign::Inside => "inside",
        HullAlign::Centre => "centre",
        HullAlign::Outside => "outside",
    }
}

/// The next alignment round the `[`/`]` cycle, forwards or back.
fn align_cycled(align: HullAlign, forward: bool) -> HullAlign {
    match (align, forward) {
        (HullAlign::Inside, true) | (HullAlign::Outside, false) => HullAlign::Centre,
        (HullAlign::Centre, true) | (HullAlign::Inside, false) => HullAlign::Outside,
        (HullAlign::Outside, true) | (HullAlign::Centre, false) => HullAlign::Inside,
    }
}

/// Harness-side overrides on the current scene's hull dials, applied to every
/// hull so a setting can be tuned by eye without a rebuild. `brush_m` is the
/// brush radius, `align` which side of the ring the line runs, `spread`
/// multiplies the brush. `None` keeps `hull_demo`'s value; the fit has no
/// such state, so it's always written.
#[derive(Clone, Copy)]
struct HullDials {
    brush_m: Option<f64>,
    align: Option<HullAlign>,
    spread: Option<f64>,
    adjusting: bool,
}

impl Default for HullDials {
    fn default() -> Self {
        Self {
            brush_m: None,
            align: None,
            spread: None,
            adjusting: true,
        }
    }
}

/// Brush step per key press and the radius the first press seeds, ground
/// metres.
const BRUSH_STEP_M: f64 = 2.0;
const BRUSH_SEED_M: f64 = 20.0;

/// The alignment the first press of either cycle key seeds.
const ALIGN_SEED: HullAlign = HullAlign::Inside;

/// Spread step per key press and the multiplier the first press seeds.
const SPREAD_STEP: f64 = 0.05;
const SPREAD_SEED: f64 = 1.0;

/// Bake-density dial step per key press, and the floor `-` cannot go below.
const BAKE_TEXELS_ACROSS_STEP: u32 = 4;
const BAKE_TEXELS_ACROSS_FLOOR: u32 = 4;

impl HullDials {
    /// The stroke fit these dials ask for.
    fn fit(&self) -> HullFit {
        if self.adjusting {
            HullFit::Adjusting
        } else {
            HullFit::Consistent
        }
    }

    /// Window title tail: the three dials, then the fit. A dial the scene
    /// still owns reads `scene` rather than a setting.
    fn title_suffix(&self) -> String {
        let brush = match self.brush_m {
            Some(m) => format!("{m:.0}"),
            None => "scene".to_string(),
        };
        let align = self.align.map_or("scene", align_name);
        let spread = match self.spread {
            Some(s) => format!("x{s:.2}"),
            None => "scene".to_string(),
        };
        let fit = if self.adjusting { "adj" } else { "con" };
        format!(" — brush:{brush} align:{align} spread:{spread} fit:{fit}")
    }
}

/// `dial` stepped by `step` and held at or above `min`, seeded at `seed` on
/// the first press.
fn stepped(dial: Option<f64>, step: f64, seed: f64, min: f64) -> Option<f64> {
    Some(match dial {
        Some(value) => (value + step).max(min),
        None => seed,
    })
}

/// Window title suffix for the `O` hull debug-outline toggle, appended
/// after `hull_demo`'s own `H`-cycle suffix so neither key's press erases
/// the other's on-screen state.
fn outline_title_suffix(enabled: bool) -> &'static str {
    if enabled { " — outlines" } else { "" }
}

/// Window title suffix for the `-`/`=` bake-density dial.
fn texels_title_suffix(bake_texels_across: u32) -> String {
    format!(" — texels {bake_texels_across}")
}

impl App {
    /// Seconds elapsed since `clock_origin`, or 0 before it is set.
    fn now_secs(&self) -> f64 {
        self.clock_origin.map_or(0.0, |origin| {
            Instant::now().duration_since(origin).as_secs_f64()
        })
    }

    /// Rebuilds the window title from every keybind's on-screen state, so no
    /// key's press erases another's.
    fn set_title(&self) {
        if let Some(window) = &self.window {
            window.set_title(&format!(
                "{WINDOW_TITLE_BASE}{}{}{}{}",
                self.hull_suffix,
                outline_title_suffix(self.hull_debug_outlines),
                self.hull_dials.title_suffix(),
                texels_title_suffix(self.bake_texels_across),
            ));
        }
    }

    /// Re-applies the current scene with the dial overrides written on:
    /// brush radius, alignment, plus fit and spread multiplier. Pushes down
    /// the same paths the mode itself does, so fills, strokes and debug
    /// lines all rebuild.
    fn apply_hull_dials(&mut self) {
        let Some(camera) = &self.camera else { return };
        let world_per_m = world_units_per_metre(world_y_to_lat(camera.pose().centre.y));
        let dials = self.hull_dials;
        let scaled: Vec<Hull> = self
            .scene_hulls
            .iter()
            .map(|hull| {
                let mut hull = hull.clone();
                if let Some(brush_m) = dials.brush_m {
                    hull.brush = brush_m * world_per_m;
                }
                if let Some(align) = dials.align {
                    hull.align = align;
                }
                hull.fit = dials.fit();
                if let Some(spread) = dials.spread {
                    hull.spread = spread;
                }
                hull
            })
            .collect();

        if scaled.is_empty() {
            return;
        }
        let camera = *camera;
        let mode = self.hull_mode;
        let Some(engine) = &mut self.engine else {
            return;
        };
        crate::hull_demo::apply(engine, mode, &scaled, &camera);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.engine.is_some() {
            return;
        }

        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title(WINDOW_TITLE_BASE)
                        .with_inner_size(LogicalSize::new(WINDOW_WIDTH, WINDOW_HEIGHT))
                        .with_resizable(true),
                )
                .unwrap(),
        );

        let physical = window.inner_size();
        let mut engine =
            pollster::block_on(Engine::new(window.clone(), physical.width, physical.height));

        if let Some(source) = build_tile_source() {
            engine.set_tile_source(source);
        }
        apply_loaded_palette(&mut engine);

        let logical = physical_to_logical(
            window.scale_factor(),
            DVec2::new(physical.width as f64, physical.height as f64),
        );
        let camera = Camera::new(
            Pose {
                centre: engine.anchor(),
                zoom: INITIAL_ZOOM,
                bearing: 0.0,
                pitch: 0.0,
            },
            Viewport::new(logical.x, logical.y),
        );

        // Nothing guarantees an initial `RedrawRequested`; without this the window
        // stays blank until the first input event triggers a redraw.
        window.request_redraw();

        self.bake_texels_across = engine.bake_texels_across();
        self.engine = Some(engine);
        self.camera = Some(camera);
        self.inertia = Some(Inertia::new());
        self.clock_origin = Some(Instant::now());
        self.window = Some(window);
        // Shows the hull dials' starting state, before any key is pressed.
        self.set_title();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                let now = self.now_secs();
                let dt = self
                    .last_frame_secs
                    .map_or(0.0, |last| (now - last).max(0.0));
                self.last_frame_secs = Some(now);

                let flinging =
                    if let (Some(inertia), Some(camera)) = (&mut self.inertia, &mut self.camera) {
                        inertia.tick(camera, dt)
                    } else {
                        false
                    };

                if let (Some(engine), Some(camera)) = (&mut self.engine, &self.camera)
                    && (engine.render(camera) || flinging)
                    && let Some(window) = &self.window
                {
                    window.request_redraw();
                }
            }
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                if let Some(engine) = &mut self.engine {
                    engine.resize(size.width, size.height);
                }
                if let Some(window) = &self.window {
                    let scale = window.scale_factor();
                    if let Some(camera) = &mut self.camera {
                        let logical = physical_to_logical(
                            scale,
                            DVec2::new(size.width as f64, size.height as f64),
                        );
                        camera.set_viewport(Viewport::new(logical.x, logical.y));
                    }
                    window.request_redraw();
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                // Zooming about the cursor while pan is flinging would read a moving
                // anchor; rotate/pitch flings are unaffected by a zoom.
                if let Some(inertia) = &mut self.inertia {
                    inertia.cancel_pan();
                }
                if let (Some(camera), Some(cursor)) = (&mut self.camera, self.cursor_pos) {
                    let amount = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y as f64,
                        MouseScrollDelta::PixelDelta(pos) => pos.y * 0.005,
                    };
                    camera.zoom_at(cursor.x, cursor.y, amount);
                    if let Some(window) = &self.window {
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let scale = self.window.as_ref().map_or(1.0, |w| w.scale_factor());
                let logical = physical_to_logical(scale, DVec2::new(position.x, position.y));
                let t = self.now_secs();

                if let (Some(camera), Some(inertia)) = (&mut self.camera, &mut self.inertia) {
                    if let Some(anchor) = self.drag_anchor {
                        camera.drag_to(logical.x, logical.y, anchor);
                        inertia.record_pan(camera.pose().centre, t);
                        if let Some(window) = &self.window {
                            window.request_redraw();
                        }
                    }

                    if let Some(mode) = self.right_drag_mode {
                        match mode {
                            RightDragMode::Pitch => {
                                let dy = logical.y - self.pitch_from.unwrap();
                                camera.pitch_by(dy);
                                self.pitch_from = Some(logical.y);
                                inertia.record_pitch(camera.pose().pitch, t);
                            }
                            RightDragMode::Rotate => {
                                // Fades rotation in over the first `R_MIN` px of pivot
                                // distance, so a press right at the pivot doesn't spin
                                // wildly on a tiny, noisy angle.
                                const R_MIN: f64 = 50.0;
                                let pivot = self.rotate_pivot_from.unwrap();
                                let prev = self.cursor_pos.unwrap();
                                let r = (logical - pivot).length();
                                if r >= 1e-6 {
                                    let prev_angle = (prev.y - pivot.y).atan2(prev.x - pivot.x);
                                    let cur_angle =
                                        (logical.y - pivot.y).atan2(logical.x - pivot.x);
                                    let mut dtheta = cur_angle - prev_angle;
                                    dtheta = (dtheta + PI).rem_euclid(TAU) - PI;
                                    dtheta *= (r / R_MIN).min(1.0);
                                    camera.rotate_at(pivot.x, pivot.y, dtheta);
                                    inertia.record_rotate(camera.pose().bearing, pivot, t);
                                }
                            }
                        }
                        if let Some(window) = &self.window {
                            window.request_redraw();
                        }
                    }
                }
                self.cursor_pos = Some(logical);
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if !event.repeat
                    && event.state == ElementState::Pressed
                    && let Some(engine) = &mut self.engine
                {
                    let mut dials_changed = false;
                    let needs_redraw = match event.physical_key {
                        PhysicalKey::Code(KeyCode::KeyB) => {
                            engine.toggle_checkerboard();
                            true
                        }
                        PhysicalKey::Code(KeyCode::KeyL) => {
                            engine.toggle_band_overlay();
                            true
                        }
                        PhysicalKey::Code(KeyCode::KeyP) => {
                            apply_loaded_palette(engine);
                            true
                        }
                        PhysicalKey::Code(KeyCode::KeyC) => {
                            if let Some(camera) = &self.camera {
                                crate::patina_demo::cycle(&mut self.patina_mode, engine, camera);
                            }
                            true
                        }
                        PhysicalKey::Code(KeyCode::KeyH) => {
                            if let Some(camera) = &self.camera {
                                // The scene as built, before the dials go
                                // back on.
                                let (suffix, hulls) =
                                    crate::hull_demo::cycle(&mut self.hull_mode, engine, camera);
                                self.hull_suffix = suffix;
                                self.scene_hulls = hulls;
                            }
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::KeyO) => {
                            self.hull_debug_outlines = !self.hull_debug_outlines;
                            engine.set_hull_debug_outlines(self.hull_debug_outlines);
                            true
                        }
                        PhysicalKey::Code(KeyCode::Comma) => {
                            self.hull_dials.brush_m =
                                stepped(self.hull_dials.brush_m, -BRUSH_STEP_M, BRUSH_SEED_M, 0.0);
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::Period) => {
                            self.hull_dials.brush_m =
                                stepped(self.hull_dials.brush_m, BRUSH_STEP_M, BRUSH_SEED_M, 0.0);
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::BracketLeft) => {
                            self.hull_dials.align = Some(
                                self.hull_dials
                                    .align
                                    .map_or(ALIGN_SEED, |a| align_cycled(a, false)),
                            );
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::BracketRight) => {
                            self.hull_dials.align = Some(
                                self.hull_dials
                                    .align
                                    .map_or(ALIGN_SEED, |a| align_cycled(a, true)),
                            );
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::Semicolon) => {
                            self.hull_dials.spread =
                                stepped(self.hull_dials.spread, -SPREAD_STEP, SPREAD_SEED, 0.0);
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::Quote) => {
                            self.hull_dials.spread =
                                stepped(self.hull_dials.spread, SPREAD_STEP, SPREAD_SEED, 0.0);
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::KeyF) => {
                            self.hull_dials.adjusting = !self.hull_dials.adjusting;
                            dials_changed = true;
                            true
                        }
                        // The mode presets, in the dials' own terms: no brush
                        // is the bare ring, and inside alignment at the plain
                        // spread puts the ink's outer edge on it, either fit.
                        PhysicalKey::Code(KeyCode::Digit1) => {
                            self.hull_dials.brush_m = Some(0.0);
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::Digit2 | KeyCode::Digit3) => {
                            self.hull_dials.align = Some(HullAlign::Inside);
                            self.hull_dials.spread = Some(SPREAD_SEED);
                            self.hull_dials.adjusting =
                                event.physical_key == PhysicalKey::Code(KeyCode::Digit3);
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::Digit0) => {
                            self.hull_dials = HullDials::default();
                            dials_changed = true;
                            true
                        }
                        PhysicalKey::Code(KeyCode::Minus) => {
                            self.bake_texels_across = self
                                .bake_texels_across
                                .saturating_sub(BAKE_TEXELS_ACROSS_STEP)
                                .max(BAKE_TEXELS_ACROSS_FLOOR);
                            let stats = engine.set_bake_texels_across(self.bake_texels_across);
                            crate::hull_demo::log_push(&stats);
                            true
                        }
                        PhysicalKey::Code(KeyCode::Equal) => {
                            self.bake_texels_across += BAKE_TEXELS_ACROSS_STEP;
                            let stats = engine.set_bake_texels_across(self.bake_texels_across);
                            crate::hull_demo::log_push(&stats);
                            true
                        }
                        _ => false,
                    };
                    if dials_changed {
                        self.apply_hull_dials();
                    }
                    if needs_redraw {
                        self.set_title();
                        if let Some(window) = &self.window {
                            window.request_redraw();
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if state == ElementState::Pressed
                    && let Some(inertia) = &mut self.inertia
                {
                    inertia.cancel_all();
                }
                let t = self.now_secs();

                if button == MouseButton::Left
                    && let Some(camera) = &mut self.camera
                {
                    if state == ElementState::Pressed {
                        let cursor = self.cursor_pos.unwrap();
                        self.drag_anchor = Some(camera.screen_to_ground_pan(cursor.x, cursor.y));
                    }
                    if state == ElementState::Released {
                        self.drag_anchor = None;
                        if let Some(inertia) = &mut self.inertia {
                            inertia.release_pan(camera, t);
                        }
                    }
                }
                if button == MouseButton::Right {
                    if state == ElementState::Pressed {
                        let cursor = self.cursor_pos.unwrap();
                        if self.modifiers.shift_key() {
                            self.right_drag_mode = Some(RightDragMode::Pitch);
                            self.pitch_from = Some(cursor.y);
                        } else {
                            self.right_drag_mode = Some(RightDragMode::Rotate);
                            self.rotate_pivot_from = Some(cursor);
                        }
                    }
                    if state == ElementState::Released {
                        if let Some(inertia) = &mut self.inertia {
                            match self.right_drag_mode {
                                Some(RightDragMode::Pitch) => inertia.release_pitch(t),
                                Some(RightDragMode::Rotate) => inertia.release_rotate(t),
                                None => {}
                            }
                        }
                        self.right_drag_mode = None;
                        self.pitch_from = None;
                        self.rotate_pivot_from = None;
                    }
                }
            }
            _ => (),
        }
    }
}

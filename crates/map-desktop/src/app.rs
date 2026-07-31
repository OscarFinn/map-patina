//! winit `ApplicationHandler` driving `map_core::render::Engine`: window lifecycle,
//! redraw scheduling, and mouse/keyboard input translated into camera gestures.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use glam::DVec2;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, ModifiersState};
use winit::window::{Window, WindowId};

use map_core::camera::{Camera, Pose, Viewport};
use map_core::render::Engine;

/// Initial window size, logical px: portrait phone aspect ratio.
const WINDOW_WIDTH: f64 = 400.0;
const WINDOW_HEIGHT: f64 = 800.0;

/// Initial zoom: matches the app's starting zoom, for direct comparison.
const INITIAL_ZOOM: f64 = 14.5;

/// Left-drag pan behaviour, cycled with the `M` key.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum PanMode {
    /// Anchor captured with `screen_to_world`: unsaturated, follows the cursor exactly.
    Raw,
    /// Anchor captured with `screen_to_ground_pan`: saturated, capped drag speed.
    #[default]
    Saturated,
    /// No anchor: constant-speed pan from the frame-to-frame pixel delta.
    Delta,
}

impl PanMode {
    fn next(self) -> Self {
        match self {
            PanMode::Raw => PanMode::Saturated,
            PanMode::Saturated => PanMode::Delta,
            PanMode::Delta => PanMode::Raw,
        }
    }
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
    pan_mode: PanMode,
    // Logical px throughout: `Camera` works in logical px, winit events are physical.
    drag_from: Option<DVec2>,
    drag_anchor: Option<DVec2>,
    cursor_pos: Option<DVec2>,
    pitch_from: Option<f64>,
    right_drag_mode: Option<RightDragMode>,
    rotate_pivot_from: Option<DVec2>,
    modifiers: ModifiersState,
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
                        .with_title("Patina Map")
                        .with_inner_size(LogicalSize::new(WINDOW_WIDTH, WINDOW_HEIGHT))
                        .with_resizable(true),
                )
                .unwrap(),
        );

        let physical = window.inner_size();
        let engine =
            pollster::block_on(Engine::new(window.clone(), physical.width, physical.height));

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

        self.engine = Some(engine);
        self.camera = Some(camera);
        self.window = Some(window);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                if let (Some(engine), Some(camera)) = (&mut self.engine, &self.camera)
                    && engine.render(camera)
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

                if let Some(camera) = &mut self.camera {
                    if let Some(anchor) = self.drag_anchor {
                        match self.pan_mode {
                            PanMode::Delta => {
                                let prev = self.drag_from.unwrap();
                                camera.drag_by(logical.x - prev.x, logical.y - prev.y);
                                self.drag_from = Some(logical);
                            }
                            PanMode::Raw | PanMode::Saturated => {
                                camera.drag_to(logical.x, logical.y, anchor);
                            }
                        }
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
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed
                    && !event.repeat
                    && event.logical_key == Key::Character("m".into()) =>
            {
                self.pan_mode = self.pan_mode.next();
                log::info!("pan mode: {:?}", self.pan_mode);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left
                    && let Some(camera) = &mut self.camera
                {
                    if state == ElementState::Pressed {
                        let cursor = self.cursor_pos.unwrap();
                        self.drag_from = Some(cursor);
                        self.drag_anchor = Some(match self.pan_mode {
                            PanMode::Raw => camera.screen_to_world(cursor.x, cursor.y),
                            PanMode::Saturated | PanMode::Delta => {
                                camera.screen_to_ground_pan(cursor.x, cursor.y)
                            }
                        });
                    }
                    if state == ElementState::Released {
                        self.drag_from = None;
                        self.drag_anchor = None;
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

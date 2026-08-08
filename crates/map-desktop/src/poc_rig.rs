//! TEMP: hull-look debug rig — mode + per-mode tunable params
//! for the `T`/`Y`/`U`/`I`/`O` keybinds in `app.rs`. Pushes
//! `Engine::set_hull_debug`; the hulls themselves stay whatever `H` set.

use map_core::render::Engine;

/// TEMP: `T` keybind cycle state:
/// off -> rings -> wash -> glow -> composed -> off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Off,
    Rings,
    Wash,
    Glow,
    // TEMP: layered hull look — glow + subtle rings + border.
    Composed,
}

impl Mode {
    fn next(self) -> Self {
        match self {
            Mode::Off => Mode::Rings,
            Mode::Rings => Mode::Wash,
            Mode::Wash => Mode::Glow,
            Mode::Glow => Mode::Composed,
            Mode::Composed => Mode::Off,
        }
    }

    /// Index the tile shaders switch on (`imm.debug.x`).
    fn debug_index(self) -> f32 {
        match self {
            Mode::Off => 0.0,
            Mode::Rings => 1.0,
            Mode::Wash => 2.0,
            Mode::Glow => 3.0,
            Mode::Composed => 4.0,
        }
    }
}

/// TEMP: each mode's own default (p1, p2), used on first entry
/// and remembered thereafter (`Rig`'s fields).
const RINGS_DEFAULT: (f32, f32) = (0.125, 0.35);
const WASH_DEFAULT: (f32, f32) = (0.35, 0.12);
const GLOW_DEFAULT: (f32, f32) = (2.0, 0.5);
/// TEMP: composed mode's default (p1 glow falloff, p2 ring alpha).
const COMPOSED_DEFAULT: (f32, f32) = (2.0, 0.18);

/// TEMP: multiplicative step for the `Y`/`U`/`I`/`O` nudges.
const PARAM_STEP: f32 = 1.15;

/// TEMP: rig state — current mode plus each mode's own p1/p2,
/// kept independently so cycling `T` past a mode doesn't lose its tuning.
pub struct Rig {
    mode: Mode,
    rings: (f32, f32),
    wash: (f32, f32),
    glow: (f32, f32),
    composed: (f32, f32),
}

impl Default for Rig {
    fn default() -> Self {
        Rig {
            mode: Mode::Off,
            rings: RINGS_DEFAULT,
            wash: WASH_DEFAULT,
            glow: GLOW_DEFAULT,
            composed: COMPOSED_DEFAULT,
        }
    }
}

impl Rig {
    fn params(&self) -> (f32, f32) {
        match self.mode {
            Mode::Off => (0.0, 0.0),
            Mode::Rings => self.rings,
            Mode::Wash => self.wash,
            Mode::Glow => self.glow,
            Mode::Composed => self.composed,
        }
    }

    fn params_mut(&mut self) -> Option<&mut (f32, f32)> {
        match self.mode {
            Mode::Off => None,
            Mode::Rings => Some(&mut self.rings),
            Mode::Wash => Some(&mut self.wash),
            Mode::Glow => Some(&mut self.glow),
            Mode::Composed => Some(&mut self.composed),
        }
    }

    fn push(&self, engine: &mut Engine) {
        let (p1, p2) = self.params();
        engine.set_hull_debug([self.mode.debug_index(), p1, p2, 0.0]);
    }

    fn log(&self) {
        let (p1, p2) = self.params();
        log::info!("hull debug rig: mode {:?} p1={p1:.4} p2={p2:.4}", self.mode);
    }

    /// `T` — cycles mode off -> rings -> wash -> glow -> off, pushing the
    /// new mode's own remembered params.
    pub fn cycle_mode(&mut self, engine: &mut Engine) {
        self.mode = self.mode.next();
        self.push(engine);
        self.log();
    }

    /// `Y`/`U` — divides/multiplies p1 by `PARAM_STEP`. No-op while off.
    pub fn nudge_p1(&mut self, engine: &mut Engine, multiply: bool) {
        self.nudge(engine, multiply, |params| &mut params.0);
    }

    /// `I`/`O` — divides/multiplies p2 by `PARAM_STEP`. No-op while off.
    pub fn nudge_p2(&mut self, engine: &mut Engine, multiply: bool) {
        self.nudge(engine, multiply, |params| &mut params.1);
    }

    fn nudge(
        &mut self,
        engine: &mut Engine,
        multiply: bool,
        param: impl FnOnce(&mut (f32, f32)) -> &mut f32,
    ) {
        let factor = if multiply {
            PARAM_STEP
        } else {
            1.0 / PARAM_STEP
        };
        let Some(params) = self.params_mut() else {
            log::info!("hull debug rig: mode off, nudge ignored");
            return;
        };
        *param(params) *= factor;
        self.push(engine);
        self.log();
    }
}

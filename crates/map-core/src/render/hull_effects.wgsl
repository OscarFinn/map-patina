// Shared hull-effect fragment, stitched into both tile_fill.wgsl and
// tile_line.wgsl by build.rs.

// Hull composed-look layer tunables, settled by eye.
const GLOW_STRENGTH: f32 = 0.55; // Edge glow's peak mix toward hull_col.
const GLOW_FALLOFF: f32 = 2.0; // Edge glow's inward falloff exponent.
const RING_PITCH: f32 = 0.25; // Ring spacing, edge-distance units.
const RING_DUTY: f32 = 0.35; // Ring band width as a fraction of RING_PITCH.
const RING_ALPHA: f32 = 0.18; // Ring layer's mix toward hull_col.
const BORDER_W: f32 = 0.06; // Border band width, edge-distance units.
const BORDER_ALPHA: f32 = 0.9; // Border layer's mix toward hull_col.

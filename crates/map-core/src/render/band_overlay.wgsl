// Per-tile placement transform + this draw's band tint, one immediate block:
// both vary per draw within a single pass (same contract as tile_fill.wgsl's
// transform).
struct BandOverlay {
    transform: mat4x4f,
    color: vec4f,
}
var<immediate> band: BandOverlay;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) color: vec4f,
}

@vertex
fn vs_main(@location(0) pos: vec2f) -> VsOut {
    var out: VsOut;
    out.pos = band.transform * vec4f(pos, 0.0, 1.0);
    out.color = band.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return in.color;
}

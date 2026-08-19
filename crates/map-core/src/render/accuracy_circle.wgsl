// Placement transform + this draw's tint, one immediate block: both vary
// per draw (fill vs edge) within the pass -- same contract as
// band_overlay.wgsl's own BandOverlay immediate.
struct AccuracyCircle {
    transform: mat4x4f,
    color: vec4f,
}
var<immediate> circle: AccuracyCircle;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) color: vec4f,
}

@vertex
fn vs_main(@location(0) pos: vec2f) -> VsOut {
    var out: VsOut;
    out.pos = circle.transform * vec4f(pos, 0.0, 1.0);
    out.color = circle.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return in.color;
}

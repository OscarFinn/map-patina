// Per-tile placement transform, same contract as tile_fill.wgsl's — placed at
// an owned child's rect (see `render::mod`'s `owned_children`). The fragment
// stage exists only for pass compatibility: its colour writes are masked off,
// this pipeline writes the stencil attachment alone.
var<immediate> transform: mat4x4f;

@vertex
fn vs_main(@location(0) pos: vec2f) -> @builtin(position) vec4f {
    return transform * vec4f(pos, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4f {
    return vec4f(0.0);
}

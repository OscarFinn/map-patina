# `shapes_v1.hex` — the shared `map_set_shapes` fixture

`shapes_v1.hex` is one version-1 push buffer as whitespace-separated hex
bytes: the header on the first line, then one line per stack, then one line
per shape. Whitespace carries no meaning — a reader strips it. The layout
itself is the doc comment on `crates/map-ffi/src/shapes.rs`.

Both sides of the wire pin themselves to this file: the Rust parser proves it
reads the scene below out of it, and the Dart writer proves it produces these
bytes for the same scene.

## The scene

Two style stacks:

0. One solid fill, sRGB `(255, 96, 32)` at alpha 200. No strokes.
1. One gradient fill — edge `(16, 32, 64)` alpha 255, interior
   `(200, 220, 255)` alpha 0, curve 2 (smoothstep), span 0.5, hue direction 1
   (anticlockwise) — plus two strokes, in paint order:
   - width 2 px, offset 0.0, white, align 1 (centre);
   - width 12 m, offset 0.25, black at alpha 128, align 0 (inside).

Three shapes, in paint order, all near longitude 0 / latitude 51.5:

0. A triangle: `(0.0, 51.5)`, `(0.001, 51.5)`, `(0.001, 51.501)`. Brush 8 m,
   align 0 (inside), fit 0 (adjusting), spread 1.0, style 0, opacity 1.0.
1. A capsule: `(0.002, 51.5)`, `(0.003, 51.5)`. Brush 20 m, align 1 (centre),
   fit 1 (consistent), spread 1.25, style 1, opacity 0.75.
2. A circle: `(0.004, 51.502)`. Brush 30 m, align 2 (outside), fit 0
   (adjusting), spread 1.0, style 1, opacity 0.5.

Every float is exact in its own width, so the bytes are reproducible from the
decimal values above on either side.

# Map Patina

Part of **Patina**: [app](https://github.com/OscarFinn/geo-social-app-frontend) · [backend](https://github.com/OscarFinn/geo-social-app-backend) · [map renderer](https://github.com/OscarFinn/map-patina)

Map Patina is a map renderer written in Rust on wgpu. It draws vector map tiles plus the
app's own map content, and runs inside Patina's Flutter app on iOS and Android. Patina is a
location-based social app where you have to get close to posts to read them.

## What it does

- **Vector tiles** — fetches MapTiler vector tiles over HTTPS behind a size-capped disk
  cache, then decodes and tessellates them on a worker pool.
- **Patina** — tints roads and buildings by a strength field of map cells sent from the
  backend, so busy areas show through the map's own colours. The app sets the palette
  and patina colour at runtime.
- **Layered shapes** — the app's map content is drawn as shapes with stacked fills and
  strokes, rendered from per-shape distance fields baked for the GPU.
- **Camera** — pan, zoom, rotate and pitch with fling inertia, fit-to-bounds, and a
  location puck with a heading cone.

## How it plugs into Flutter

- `map-ffi` is a hand-written C ABI called from Dart over `dart:ffi`: an opaque pointer and
  plain scalars, no structs across the boundary. Shapes cross as one flat byte buffer.
- The engine renders offscreen into a Flutter `Texture`: on iOS through IOSurface-backed
  pixel buffers imported into Metal, on Android through JNI and Flutter's SurfaceProducer.
- Every per-frame call is FFI. The platform channel only carries lifecycle messages.

## Layout

```
crates/map-core/     the engine: camera, tiles, render, input
crates/map-ffi/      C ABI for Flutter
crates/map-desktop/  desktop window for developing without a phone
dart/                the Flutter package the app depends on
platform/            Android (Kotlin) and iOS (Swift) texture hosts
```

## License

Copyright © 2026 Oscar Finn. All rights reserved.

This code is public for portfolio viewing only. No license is granted to use, copy,
modify, or distribute it.

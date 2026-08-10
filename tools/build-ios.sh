#!/usr/bin/env bash
# Builds map-ffi's iOS staticlib for both device and simulator targets and
# packages them into an xcframework Xcode can link against directly.
#
# Usage:
#   tools/build-ios.sh          # run from the repo root, or anywhere
#
# Output: platform/ios/out/MapFfi.xcframework (gitignored -- rebuild it,
# don't commit it). Release profile only for now -- no debug/device-vs-sim
# flag; add one if a debugging need for it shows up.
#
# -----------------------------------------------------------------------
# Link contract for the CONSUMING RUNNER -- this is the frontend repo's job,
# documented here because this script is where the xcframework comes from.
# This script itself never touches a frontend checkout.
#
# - Link MapFfi.xcframework into the APP TARGET, not a framework of its own:
#   `DynamicLibrary.process()` (dart/lib/src/bindings.dart) needs the
#   symbols in the running image, not in a separate loadable framework.
# - `-force_load` the static lib (or `-all_load`) in the app target's
#   OTHER_LDFLAGS. Swift only references the map_init_ios_texture /
#   map_set_frame_ready_callback / map_set_ios_targets / map_destroy
#   symbols via map_ffi.h -- without -force_load the linker dead-strips
#   every symbol Swift never calls directly, including map_render,
#   map_set_hulls, and everything else dart:ffi looks up at runtime. This
#   is the classic iOS FFI trap: it "builds fine" and dies at first
#   dart:ffi lookup. Verify with:
#     nm -gU Runner.app/Runner | grep map_render
# - Add platform/ios/MapTexture.swift to the Runner target; `#include
#   "map_ffi.h"` in the bridging header; construct
#   MapTexture(lifecycleChannel:textureRegistry:) once and retain it for
#   the app's whole lifetime in AppDelegate -- the frame-ready callback
#   context is borrow-for-lifetime (see MapTexture.swift's init doc).
# -----------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
IOS_DIR="$REPO_ROOT/platform/ios"
OUT_DIR="$IOS_DIR/out"
XCFRAMEWORK="$OUT_DIR/MapFfi.xcframework"
HEADERS_STAGING="$OUT_DIR/.headers"

DEVICE_TARGET="aarch64-apple-ios"
SIM_TARGET="aarch64-apple-ios-sim"

echo "Adding iOS Rust targets (idempotent)..."
rustup target add "$DEVICE_TARGET" "$SIM_TARGET"

echo "Building map-ffi (release) for $DEVICE_TARGET..."
cargo build -p map-ffi --release --target "$DEVICE_TARGET" --manifest-path "$REPO_ROOT/Cargo.toml"

echo "Building map-ffi (release) for $SIM_TARGET..."
cargo build -p map-ffi --release --target "$SIM_TARGET" --manifest-path "$REPO_ROOT/Cargo.toml"

DEVICE_LIB="$REPO_ROOT/target/$DEVICE_TARGET/release/libmap_ffi.a"
SIM_LIB="$REPO_ROOT/target/$SIM_TARGET/release/libmap_ffi.a"

for lib in "$DEVICE_LIB" "$SIM_LIB"; do
    if [[ ! -f "$lib" ]]; then
        echo "error: expected build output not found at $lib" >&2
        exit 1
    fi
done

# xcodebuild bundles a -headers dir's whole contents into the slice's
# Headers/ folder -- stage just map_ffi.h so MapTexture.swift and .gitkeep
# don't ride along.
rm -rf "$HEADERS_STAGING"
mkdir -p "$HEADERS_STAGING"
cp "$IOS_DIR/map_ffi.h" "$HEADERS_STAGING/"

echo "Creating $XCFRAMEWORK..."
rm -rf "$XCFRAMEWORK"
mkdir -p "$OUT_DIR"
xcodebuild -create-xcframework \
    -library "$DEVICE_LIB" -headers "$HEADERS_STAGING" \
    -library "$SIM_LIB" -headers "$HEADERS_STAGING" \
    -output "$XCFRAMEWORK"

rm -rf "$HEADERS_STAGING"

echo "Built $XCFRAMEWORK"

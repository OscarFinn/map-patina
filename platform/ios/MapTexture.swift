import CoreVideo
import Flutter
import IOSurface
import UIKit

/// iOS external-texture route: host object (NOT a view) owning a pool of
/// `CVPixelBuffer`s whose IOSurfaces are imported as the Rust `MapEngine`'s offscreen
/// render targets. Mirrors `MapTexture.kt`'s protocol over the `patina-map/lifecycle`
/// channel: `setSize` (first call creates the pool + engine + registers the texture;
/// later calls rebuild the pool), `attach`, `dispose`, `recreateEngine`.
///
/// No `surfaceDestroyed` path: unlike Android's `SurfaceProducer` there's no
/// background/foreground surface-loss cycle here -- the pool lives for the app's
/// lifetime; `dispose`/`recreateEngine` tear down and rebuild it directly instead.
final class MapTexture: NSObject, FlutterTexture {
    private static let bufferCount = 3
    // Mirror of MapStatus::Ok in map-ffi/src/error.rs -- kept in sync by hand.
    private static let statusOk: Int32 = 0

    private let lifecycleChannel: FlutterMethodChannel
    private let textureRegistry: FlutterTextureRegistry

    private var pixelBuffers: [CVPixelBuffer] = []
    private var enginePtr: UnsafeMutableRawPointer?
    // -1 = not yet registered with the texture registry.
    private var textureId: Int64 = -1

    // Remembered (physical px + dpr) so recreateEngine can rebuild without Dart
    // resending setSize.
    private var width: Int = 0
    private var height: Int = 0
    private var dpr: Double = 0

    /// Index into `pixelBuffers` most recently completed by Rust. Written by the C
    /// callback registered in `registerFrameReadyCallback`, which fires synchronously
    /// inside `map_render` -- called from Dart's ticker via dart:ffi on Flutter's UI
    /// (Dart isolate) thread, NOT the platform main thread. `copyPixelBuffer()` runs on
    /// Flutter's raster thread, so this is a genuine cross-thread read; a plain `Int`
    /// write/read isn't a realistic tearing concern, so no lock guards it. `-1` until
    /// the first frame lands.
    private var latestIndex: Int = -1

    init(lifecycleChannel: FlutterMethodChannel, textureRegistry: FlutterTextureRegistry) {
        self.lifecycleChannel = lifecycleChannel
        self.textureRegistry = textureRegistry
        super.init()
        lifecycleChannel.setMethodCallHandler { [weak self] call, result in
            self?.onMethodCall(call, result)
        }
    }

    private func onMethodCall(_ call: FlutterMethodCall, _ result: @escaping FlutterResult) {
        // THREAD: Flutter's MethodChannel dispatch lands on the platform main thread.
        switch call.method {
        case "setSize":
            if let args = call.arguments as? [String: Any],
                let w = (args["width"] as? NSNumber)?.intValue,
                let h = (args["height"] as? NSNumber)?.intValue,
                let d = (args["dpr"] as? NSNumber)?.doubleValue
            {
                setSize(width: w, height: h, dpr: d)
            }
            result(nil)
        case "attach":
            attach()
            result(nil)
        case "dispose":
            dispose()
            result(nil)
        case "recreateEngine":
            recreateEngine()
            result(nil)
        default:
            result(FlutterMethodNotImplemented)
        }
    }

    private func setSize(width w: Int, height h: Int, dpr d: Double) {
        // Mirrors Kotlin's zero/negative-size guard: Flutter can lay this out at zero
        // size briefly before its final constraints resolve.
        guard w > 0, h > 0 else { return }
        width = w
        height = h
        dpr = d

        if enginePtr == nil {
            createEngine()
        } else {
            rebuildPool()
        }
    }

    // First-size handoff: builds the pool, inits the engine around it, registers the
    // frame-ready callback and the FlutterTexture, then sends the one-time
    // engineCreated handoff.
    private func createEngine() {
        guard let buffers = makePool(), let pointers = surfacePointers(for: buffers) else {
            NSLog("MapTexture: createEngine: pool creation failed")
            return
        }

        let raw = pointers.withUnsafeBufferPointer { buf in
            map_init_ios_texture(buf.baseAddress, Int32(buf.count), UInt32(width), UInt32(height), dpr)
        }
        guard raw != 0 else {
            NSLog("MapTexture: map_init_ios_texture failed")
            return
        }
        // map_init_ios_texture returns the engine's address as an int64 (the boundary
        // is scalars-only) -- converted to a pointer once here and held from here on.
        let ptr = UnsafeMutableRawPointer(bitPattern: Int(raw))!
        enginePtr = ptr
        pixelBuffers = buffers
        latestIndex = -1

        registerFrameReadyCallback(ptr)
        textureId = textureRegistry.register(self)
        announceEngineCreated()
    }

    // Resize path: rebuilds the pool at the new size and hands it to the already-live
    // engine via map_set_ios_targets. No engineCreated re-fire -- the texture id and
    // engine pointer Dart already holds are unchanged.
    private func rebuildPool() {
        guard let ptr = enginePtr else { return }
        guard let buffers = makePool(), let pointers = surfacePointers(for: buffers) else {
            NSLog("MapTexture: rebuildPool: pool creation failed")
            return
        }
        let status = pointers.withUnsafeBufferPointer { buf in
            map_set_ios_targets(ptr, buf.baseAddress, Int32(buf.count), UInt32(width), UInt32(height), dpr)
        }
        guard status == Self.statusOk else {
            NSLog("MapTexture: map_set_ios_targets failed, status=\(status)")
            return
        }
        pixelBuffers = buffers
        latestIndex = -1
    }

    private func makePool() -> [CVPixelBuffer]? {
        var buffers: [CVPixelBuffer] = []
        for _ in 0..<Self.bufferCount {
            guard let buffer = Self.makePixelBuffer(width: width, height: height) else {
                return nil
            }
            buffers.append(buffer)
        }
        return buffers
    }

    private func surfacePointers(for buffers: [CVPixelBuffer]) -> [UnsafeMutableRawPointer?]? {
        let pointers: [UnsafeMutableRawPointer?] = buffers.map { buffer in
            guard let surface = CVPixelBufferGetIOSurface(buffer)?.takeUnretainedValue() else { return nil }
            return Unmanaged.passUnretained(surface).toOpaque()
        }
        guard !pointers.contains(where: { $0 == nil }) else {
            NSLog("MapTexture: CVPixelBufferGetIOSurface failed for one or more buffers")
            return nil
        }
        return pointers
    }

    private func registerFrameReadyCallback(_ ptr: UnsafeMutableRawPointer) {
        // THREAD: map_render (and this callback, fired from inside it) runs on
        // Flutter's UI (Dart isolate) thread via dart:ffi, NOT the platform main
        // thread. `latestIndex` updates inline so copyPixelBuffer always sees the
        // newest complete frame; textureFrameAvailable hops to main -- calling it
        // off-main breaks sampling cadence (markers ran behind, both sim and device).
        // `ctx` is borrow-for-lifetime: `self` outlives `ptr` (retained by whoever
        // owns this MapTexture for the app's lifetime -- see AppDelegate).
        let ctx = Unmanaged.passUnretained(self).toOpaque()
        map_set_frame_ready_callback(
            ptr,
            { ctxRaw, index in
                guard let ctxRaw else { return }
                let this = Unmanaged<MapTexture>.fromOpaque(ctxRaw).takeUnretainedValue()
                this.latestIndex = Int(index)
                DispatchQueue.main.async {
                    this.textureRegistry.textureFrameAvailable(this.textureId)
                }
            }, ctx)
    }

    private func clearFrameReadyCallback(_ ptr: UnsafeMutableRawPointer) {
        map_set_frame_ready_callback(ptr, nil, nil)
    }

    private func announceEngineCreated() {
        // One-time cold-path handoff: from here Dart drives every frame/gesture itself
        // via dart:ffi. No retry loop needed -- Dart just sent setSize, so its handler
        // provably exists already.
        lifecycleChannel.invokeMethod(
            "engineCreated",
            arguments: [
                "enginePtr": Int(bitPattern: enginePtr!),
                "textureId": textureId,
            ])
    }

    // Hot-restart / re-mount recovery: re-announce the live engine so a fresh Dart
    // widget re-attaches to it and its existing texture. No engine yet: the generic
    // handler already replied success above; nothing else to do.
    private func attach() {
        guard enginePtr != nil else { return }
        announceEngineCreated()
    }

    // Dart-initiated engine-death recovery (mirrors Kotlin's recreateEngine): Dart has
    // already stopped its ticker and dropped its handle before sending this, so
    // destroying synchronously here is safe. Reuses the same texture id -- this
    // object's FlutterTexture registration never changed.
    private func recreateEngine() {
        guard let ptr = enginePtr, width > 0, height > 0 else {
            NSLog("MapTexture: recreateEngine: no engine or no remembered size, ignoring")
            return
        }
        clearFrameReadyCallback(ptr)
        map_destroy(ptr)
        enginePtr = nil
        pixelBuffers = []
        latestIndex = -1

        guard let buffers = makePool(), let pointers = surfacePointers(for: buffers) else {
            NSLog("MapTexture: recreateEngine: pool creation failed")
            return
        }
        let raw = pointers.withUnsafeBufferPointer { buf in
            map_init_ios_texture(buf.baseAddress, Int32(buf.count), UInt32(width), UInt32(height), dpr)
        }
        guard raw != 0 else {
            NSLog("MapTexture: recreateEngine: map_init_ios_texture failed")
            return
        }
        let newPtr = UnsafeMutableRawPointer(bitPattern: Int(raw))!
        enginePtr = newPtr
        pixelBuffers = buffers
        registerFrameReadyCallback(newPtr)
        announceEngineCreated()
    }

    /// Releases the engine and texture registration for good (app teardown).
    func dispose() {
        if let ptr = enginePtr {
            clearFrameReadyCallback(ptr)
            map_destroy(ptr)
            enginePtr = nil
        }
        if textureId >= 0 {
            textureRegistry.unregisterTexture(textureId)
            textureId = -1
        }
        pixelBuffers = []
        latestIndex = -1
        lifecycleChannel.setMethodCallHandler(nil)
    }

    // MARK: FlutterTexture

    /// Called on Flutter's raster thread. Returns whichever buffer Rust most recently
    /// finished rendering into (see `latestIndex`'s doc); `nil` before the first frame.
    func copyPixelBuffer() -> Unmanaged<CVPixelBuffer>? {
        guard latestIndex >= 0, latestIndex < pixelBuffers.count else { return nil }
        return Unmanaged.passRetained(pixelBuffers[latestIndex])
    }

    private static func makePixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        let attrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as CFDictionary,
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &buffer
        )
        guard status == kCVReturnSuccess else {
            NSLog("MapTexture: CVPixelBufferCreate failed, status=\(status)")
            return nil
        }
        return buffer
    }
}

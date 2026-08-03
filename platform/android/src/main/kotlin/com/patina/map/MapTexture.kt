package com.patina.map

import android.os.Handler
import android.os.Looper
import android.util.Log
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.view.TextureRegistry

/**
 * Host object owning the map's SurfaceProducer, engine handle, and lifecycle channel.
 * Not a view — Dart displays the producer's texture id itself via a `Texture` widget.
 * Every JNI call runs on the Android main thread; producer callbacks are marshalled
 * there if they don't already land on it (see [runOnMain]).
 */
class MapTexture(
    private val textureRegistry: TextureRegistry,
    messenger: BinaryMessenger,
) : MethodChannel.MethodCallHandler, TextureRegistry.SurfaceProducer.Callback {

    private val channel = MethodChannel(messenger, "patina-map/lifecycle")
    private val mainHandler = Handler(Looper.getMainLooper())

    private var producer: TextureRegistry.SurfaceProducer? = null

    /** 0 = no engine yet. Only touched on the main thread (channel + producer callbacks). */
    private var enginePtr: Long = 0

    // Remembered so onSurfaceAvailable can re-init without Dart resending setSize.
    private var width: Int = 0
    private var height: Int = 0
    private var dpr: Double = 0.0

    init {
        channel.setMethodCallHandler(this)
    }

    // Runs the block on the Android main thread, hopping there first if called from elsewhere.
    private fun runOnMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            block()
        } else {
            mainHandler.post(block)
        }
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        // Android main thread: Flutter's MethodChannel contract dispatches handlers there.
        when (call.method) {
            "setSize" -> {
                @Suppress("UNCHECKED_CAST")
                val args = call.arguments as Map<String, Any>
                val w = (args["width"] as Number).toInt()
                val h = (args["height"] as Number).toInt()
                val d = (args["dpr"] as Number).toDouble()
                setSize(w, h, d)
                result.success(null)
            }

            "dispose" -> {
                dispose()
                result.success(null)
            }

            "recreateEngine" -> {
                recreateEngine()
                result.success(null)
            }

            "attach" -> {
                attach()
                result.success(null)
            }

            else -> result.notImplemented()
        }
    }

    private fun setSize(width: Int, height: Int, dpr: Double) {
        if (width <= 0 || height <= 0) return
        this.width = width
        this.height = height
        this.dpr = dpr

        val producer = this.producer ?: createProducer()
        producer.setSize(width, height)

        if (enginePtr == 0L) {
            initEngine(producer)
        } else {
            // Android main thread: guaranteed by the MethodChannel dispatch above.
            MapJni.nativeResize(enginePtr, width, height, dpr)
        }
    }

    private fun createProducer(): TextureRegistry.SurfaceProducer {
        // Manual lifecycle (the no-arg overload): appropriate for external textures per
        // TextureRegistry's own doc — the surface survives a background/foreground cycle.
        val p = textureRegistry.createSurfaceProducer()
        p.setCallback(this)
        producer = p
        return p
    }

    private fun initEngine(producer: TextureRegistry.SurfaceProducer) {
        // Android main thread: guaranteed by the caller (setSize or runOnMain below).
        val ptr = MapJni.nativeInit(producer.surface, width, height, dpr)
        if (ptr == 0L) {
            Log.e(TAG, "nativeInit failed (returned null engine pointer)")
            return
        }
        enginePtr = ptr
        // One-time cold-path handoff: Dart drives every frame/gesture itself from here via dart:ffi.
        channel.invokeMethod("engineCreated", mapOf("enginePtr" to ptr, "textureId" to producer.id()))
    }

    // Dart-initiated engine-death recovery: Dart has already stopped its ticker
    // and dropped its handle before sending this (same trust as dispose), so no
    // ack handshake is needed -- destroy is safe to run synchronously here.
    private fun recreateEngine() {
        // Android main thread: MethodChannel dispatch guarantees this, same as setSize.
        val producer = this.producer
        if (enginePtr == 0L || producer == null || width <= 0 || height <= 0) {
            Log.w(TAG, "recreateEngine: no engine or no remembered size, ignoring")
            return
        }
        val ptr = enginePtr
        enginePtr = 0
        MapJni.nativeDestroy(ptr)
        initEngine(producer)
    }

    // Hot-restart recovery: Dart's handle was wiped by the restart but this
    // object (and the native engine) survived -- re-send engineCreated so the
    // fresh widget re-attaches to the live engine and its existing texture.
    // No engine yet: reply success (already sent by the caller) and do nothing.
    // Android main thread: guaranteed by the MethodChannel dispatch above.
    private fun attach() {
        val producer = this.producer
        if (enginePtr == 0L || producer == null) return
        channel.invokeMethod(
            "engineCreated",
            mapOf("enginePtr" to enginePtr, "textureId" to producer.id()),
        )
    }

    // TextureRegistry.SurfaceProducer.Callback

    override fun onSurfaceAvailable() {
        runOnMain {
            // Producer callback; marshalled to the main thread above so nativeInit below
            // obeys the JNI single-thread contract even if this callback fires elsewhere.
            if (enginePtr != 0L || width <= 0 || height <= 0) return@runOnMain
            val producer = this.producer ?: return@runOnMain
            initEngine(producer)
        }
    }

    override fun onSurfaceCleanup() {
        runOnMain {
            // Producer callback; marshalled to the main thread and destroy runs in the 
            // reply listener — channel replies land on the main thread, exactly once.
            val ptr = enginePtr
            enginePtr = 0
            if (ptr == 0L) return@runOnMain
            channel.invokeMethod("surfaceDestroyed", null, object : MethodChannel.Result {
                override fun success(result: Any?) {
                    MapJni.nativeDestroy(ptr)
                }

                override fun error(code: String, msg: String?, details: Any?) {
                    Log.w(TAG, "surfaceDestroyed reply error: $code $msg")
                    MapJni.nativeDestroy(ptr)
                }

                override fun notImplemented() {
                    Log.w(TAG, "surfaceDestroyed: no Dart handler attached")
                    MapJni.nativeDestroy(ptr)
                }
            })
        }
    }

    /** Releases the engine and the producer/texture-registry entry for good (app teardown). */
    fun dispose() {
        if (enginePtr != 0L) {
            // Android main thread: dispose only runs from the channel handler or direct
            // host-side teardown calls, both already on the main thread.
            MapJni.nativeDestroy(enginePtr)
            enginePtr = 0
        }
        producer?.release()
        producer = null
        channel.setMethodCallHandler(null)
    }

    companion object {
        private const val TAG = "MapTexture"
    }
}

package com.patina.map

import android.view.Surface

/**
 * JNI bridge to map-ffi's Android entry points — declarations only, no logic.
 * Package and class name are load-bearing: JNI mangles them into
 * Java_com_patina_map_MapJni_native{Init,Resize,Destroy}, which is exactly
 * what crates/map-ffi/src/android.rs exports.
 */
object MapJni {
    init { System.loadLibrary("map_ffi") }

    external fun nativeInit(surface: Surface, width: Int, height: Int, dpr: Double): Long

    external fun nativeResize(engine: Long, width: Int, height: Int, dpr: Double)

    external fun nativeDestroy(engine: Long)
}

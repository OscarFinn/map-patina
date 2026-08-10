import java.io.File

plugins {
    id("com.android.library") 
}

repositories {
    google()
    mavenCentral()
    maven { url = uri("https://storage.googleapis.com/download.flutter.io") }
}

// Locates the Flutter SDK to pin the embedding artifact to the same engine build
// installed locally: FLUTTER_ROOT env var first, else `flutter` resolved off PATH.
fun resolveFlutterRoot(): File {
    val envRoot = System.getenv("FLUTTER_ROOT")
    if (!envRoot.isNullOrBlank()) return File(envRoot)

    val whichCmd = if (System.getProperty("os.name").lowercase().contains("win")) "where" else "which"
    val process = ProcessBuilder(whichCmd, "flutter").start()
    val flutterBin = process.inputStream.bufferedReader().readText().trim().lineSequence().first()
    process.waitFor()
    check(flutterBin.isNotBlank()) { "Flutter SDK not found: set FLUTTER_ROOT or put flutter on PATH" }
    // The SDK root is two levels above bin/flutter.
    return File(flutterBin).canonicalFile.parentFile.parentFile
}

val engineVersion = File(resolveFlutterRoot(), "bin/internal/engine.version").readText().trim()

android {
    namespace = "com.patina.map"
    compileSdk = 35

    defaultConfig {
        minSdk = 24
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

dependencies {
    compileOnly("io.flutter:flutter_embedding_release:1.0.0-$engineVersion")
}

// map-ffi's cdylib, built for the app's Rust engine.
val jniLibsDir = layout.projectDirectory.dir("src/main/jniLibs")
val workspaceRoot = projectDir.parentFile.parentFile // map-patina/ (the Cargo workspace root)

// Release by default: debug-profile wgpu/tessellation isn't representative of
// felt performance, and Phase 0 perf judgement lives or dies on that.
// Override with `-PcargoProfile=debug` for a Rust-side debugging session.
val cargoProfile = (project.findProperty("cargoProfile") as String?) ?: "release"

val cargoNdkBuild =
    tasks.register<Exec>("cargoNdkBuild") {
        // arm64-v8a only (Apple-Silicon emulators and modern devices are
        // arm64) -- add x86_64 only if a real need for it appears.
        description =
            "Builds map-ffi's cdylib for arm64-v8a via cargo-ndk into " +
                "src/main/jniLibs ($cargoProfile profile)."
        workingDir = workspaceRoot
        val args =
            mutableListOf(
                "cargo", "ndk", "-t", "arm64-v8a", "-o", jniLibsDir.asFile.path,
                "build", "-p", "map-ffi",
            )
        when (cargoProfile) {
            "release" -> args += "--release"
            "debug" -> {}
            else -> throw GradleException(
                "cargoProfile must be 'release' or 'debug', got '$cargoProfile'",
            )
        }
        commandLine(args)
    }

tasks.named("preBuild") {
    dependsOn(cargoNdkBuild)
}

import java.io.File

plugins {
    // AGP 9 has Kotlin support built in; a separate Kotlin plugin is rejected outright.
    id("com.android.library") version "9.0.1"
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

// map-ffi's cdylib, built for the app's Rust engine. Debug profile only for now.
val jniLibsDir = layout.projectDirectory.dir("src/main/jniLibs")
val workspaceRoot = projectDir.parentFile.parentFile // map-patina/ (the Cargo workspace root)

val cargoNdkBuild =
    tasks.register<Exec>("cargoNdkBuild") {
        description = "Builds map-ffi's cdylib for arm64-v8a via cargo-ndk into src/main/jniLibs."
        workingDir = workspaceRoot
        commandLine("cargo", "ndk", "-t", "arm64-v8a", "-o", jniLibsDir.asFile.path, "build", "-p", "map-ffi")
    }

tasks.named("preBuild") {
    dependsOn(cargoNdkBuild)
}

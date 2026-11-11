plugins {
    id("com.android.application")
}

android {
    namespace = "org.nova508.ondevice"
    compileSdk = 36

    defaultConfig {
        applicationId = "org.nova508.ondevice"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += listOf("arm64-v8a") }
        buildConfigField("String", "GIT_COMMIT", "\"${System.getenv("NOVA508_GIT_COMMIT") ?: "unknown"}\"")
    }

    buildTypes {
        // 측정용: debuggable=false 인 release 형, 디버그 키 서명(스펙 §3-1)
        release {
            isMinifyEnabled = false
            isDebuggable = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }
    buildFeatures { buildConfig = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    androidResources { noCompress += listOf("tflite") }
    testOptions { unitTests.isReturnDefaultValues = false }
}

dependencies {
    val camerax = "1.6.2"
    implementation("com.google.ai.edge.litert:litert:2.3.0")
    implementation("com.google.ai.edge.litert:litert-gpu:2.3.0")
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.activity:activity:1.10.1")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")
}

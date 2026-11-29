import com.android.build.api.variant.HostTestBuilder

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
        versionCode = 2          // 0.2.0 = 사건 v0.2 생산 판(검증 규칙) — 과거 0.1.x 판 사건과 구별
        versionName = "0.2.0"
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
        create("demo") {
            initWith(getByName("release"))
            applicationIdSuffix = ".demo"
            matchingFallbacks += listOf("release")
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

androidComponents {
    // 기본 testBuildType(debug)는 유지하고 demo의 호스트 단위시험만 추가 활성화한다.
    beforeVariants(selector().withBuildType("demo")) { variant ->
        variant.hostTests.getValue(HostTestBuilder.UNIT_TEST_TYPE).enable = true
    }
    onVariants(selector().withBuildType("demo")) { variant ->
        // Gradle 실행 전에 Python 절차로 완성되는 입력이다. Provider를 SourceSet에 전달하지 않는다.
        requireNotNull(variant.sources.assets).addStaticSourceDirectory(
            layout.buildDirectory.dir("demoBundle/assets").get().asFile.absolutePath)
    }
}

// 사건 v0.2 생산 바이트(검증 규칙): -Pnova508.eventGoldenOut=<폴더> -Pnova508.producerCommit=<40자> 가 있을 때만
// EventGoldenV02ProducerTest 가 파일을 쓴다. 없으면 메모리에서 만들고 구조만 본다(평소 testDebugUnitTest 는 추적 파일 불변).
tasks.withType<Test>().configureEach {
    for (key in listOf("nova508.eventGoldenOut", "nova508.producerCommit")) {
        providers.gradleProperty(key).orNull?.let { systemProperty(key, it) }
    }
    if (name == "testDemoUnitTest") {
        systemProperty("nova508.demoBundle", layout.buildDirectory.dir("demoBundle").get().asFile.absolutePath)
    }
}

val verifyDemoAssets by tasks.registering {
    val root = layout.buildDirectory.dir("demoBundle/assets/demo")
    inputs.dir(root)
    doLast {
        val dir = root.get().asFile
        val names = listOf("bundle.json", "models/tiny_demo_fp32.tflite", "models/tiny_demo_fp32.json",
            "inputs/demo-fixed/01-grid.png", "inputs/demo-fixed/02-stripes.png", "inputs/demo-fixed/03-dark.png")
        check(names.all { dir.resolve(it).isFile }) {
            "Generate the synthetic bundle first: python -m export.demo_bundle build --out mobile/app/build/demoBundle"
        }
    }
}
tasks.matching { it.name == "mergeDemoAssets" || it.name == "testDemoUnitTest" }.configureEach {
    dependsOn(verifyDemoAssets)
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

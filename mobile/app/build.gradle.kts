import com.android.build.api.variant.BuildConfigField
import com.android.build.api.variant.HostTestBuilder
import groovy.json.JsonSlurper
import java.io.File
import java.security.MessageDigest
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.FileSystemOperations
import org.gradle.api.provider.Property
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputDirectory
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.TaskAction
import javax.inject.Inject

plugins {
    id("com.android.application")
}

val appVersionName = "0.2.0"

abstract class StageDemoEmbeddedModel @Inject constructor(
    private val fileSystem: FileSystemOperations,
) : DefaultTask() {
    @get:InputDirectory abstract val modelDirectory: DirectoryProperty
    @get:Input abstract val modelId: Property<String>
    @get:OutputDirectory abstract val assetsDirectory: DirectoryProperty

    companion object {
        fun modelFiles(dir: File): Pair<File, File> {
            val files = dir.listFiles().orEmpty()
            val model = files.singleOrNull { it.extension == "tflite" }
            require(files.size == 2 && model != null && model.nameWithoutExtension.isNotBlank() && '\\' !in model.name) {
                "nova508.embedModelDir must contain exactly one .tflite and its same-name .json"
            }
            val sidecar = files.single { it != model }
            require(sidecar.name == "${model.nameWithoutExtension}.json" &&
                files.all { it.isFile && it.canonicalFile == it.absoluteFile }) {
                "Embedded model files must be a regular .tflite and its same-name .json in nova508.embedModelDir"
            }
            return model to sidecar
        }
    }

    @TaskAction
    fun stage() {
        val dir = modelDirectory.get().asFile
        val (model, sidecar) = modelFiles(dir)
        val assets = assetsDirectory.get().asFile
        fileSystem.sync {
            into(assets)
            from(listOf(model, sidecar)) { into("embedded-model") }
        }
        val staged = assets.resolve("embedded-model")
        val doc = JsonSlurper().parse(staged.resolve(sidecar.name)) as Map<*, *>
        require(doc["sidecar_version"] == 2) { "Embedded model sidecar_version must be 2" }
        require(doc["artifact_file"] == model.name) { "Embedded model artifact_file differs from the .tflite name" }
        require(doc["model_id"] == modelId.get()) { "Embedded model_id changed during the build" }
        require((doc["class_map_version"] as? String)?.isNotBlank() == true &&
            doc["class_map_version"] != "synth-cmap-0") {
            "Embedded model must specify a non-synthetic class map"
        }
        val digest = MessageDigest.getInstance("SHA-256")
        staged.resolve(model.name).inputStream().buffered().use { stream ->
            val buffer = ByteArray(64 * 1024)
            var size = stream.read(buffer)
            while (size != -1) {
                digest.update(buffer, 0, size)
                size = stream.read(buffer)
            }
        }
        val actual = digest.digest().joinToString("") { "%02x".format(it) }
        require(doc["artifact_sha256"] == actual) { "Embedded model artifact_sha256 differs from the .tflite bytes" }
    }
}

val livePreview = providers.gradleProperty("nova508DemoLivePreview").orNull
require(livePreview == null || livePreview in setOf("plain", "2of3")) { "Invalid live preview profile" }
val nmsIou = providers.gradleProperty("nova508DemoNmsIou").orNull
val nmsMode = providers.gradleProperty("nova508DemoNmsMode").orNull
val displayPercent = providers.gradleProperty("nova508DemoDefaultThreshold").orNull
val demoVersionCode = providers.gradleProperty("nova508DemoVersionCode").getOrElse("3")
require(demoVersionCode in setOf("3", "4")) { "Demo versionCode must be 3 or 4" }
require((nmsIou == null) == (nmsMode == null)) { "Specify both demo NMS properties" }
require(nmsIou == null || nmsIou in setOf("0.40", "0.50", "0.60", "0.70")) { "Invalid demo NMS IoU" }
require(nmsMode == null || nmsMode in setOf("aware", "agnostic")) { "Invalid demo NMS mode" }
val permittedDisplay = if (nmsIou == null) listOf(25, 50, 70) else (5..50 step 5).toList() + 70
require(displayPercent == null || displayPercent in permittedDisplay.map(Int::toString)) { "Invalid first display threshold" }
val nmsSuffix = nmsIou?.let { "-nms${it.substringAfter('.')}-$nmsMode" }.orEmpty()

android {
    namespace = "org.nova508.ondevice"
    compileSdk = 36

    defaultConfig {
        applicationId = "org.nova508.ondevice"
        minSdk = 29
        targetSdk = 35
        versionCode = 2          // 0.2.0 = 사건 v0.2 생산 판(사건 호환성 규칙) — 과거 0.1.x 판 사건과 구별
        versionName = appVersionName
        ndk { abiFilters += listOf("arm64-v8a") }
        buildConfigField("String", "GIT_COMMIT", "\"${System.getenv("NOVA508_GIT_COMMIT") ?: "unknown"}\"")
    }

    buildTypes {
        // 측정용 APK는 debuggable=false로 만들고 디버그 키로 서명한다.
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
        variant.outputs.forEach { it.versionCode.set(demoVersionCode.toInt()) }
        val fields = requireNotNull(variant.buildConfigFields)
        fields.put("NMS_MODE", BuildConfigField("String", "\"${nmsMode.orEmpty()}\"", null))
        fields.put("NMS_IOU_PERCENT", BuildConfigField("int", nmsIou?.substringAfter('.') ?: "70", null))
        fields.put("NMS_FLOOR_PERCENT", BuildConfigField("int", minOf(25, displayPercent?.toInt() ?: 70).toString(), null))
        fields.put("LIVE_PREVIEW", BuildConfigField("String", "\"${livePreview.orEmpty()}\"", null))
        val threshold = displayPercent
        requireNotNull(variant.buildConfigFields).put("DEFAULT_DISPLAY_THRESHOLD_PERCENT",
            BuildConfigField("int", threshold ?: "70", null))
        val displaySuffix = threshold?.let { "-display$it" }.orEmpty() + nmsSuffix + livePreview?.let { "-live-$it" }.orEmpty()
        // Gradle 실행 전에 Python 절차로 완성되는 입력이다. Provider를 SourceSet에 전달하지 않는다.
        requireNotNull(variant.sources.assets).addStaticSourceDirectory(
            layout.buildDirectory.dir("demoBundle/assets").get().asFile.absolutePath)

        // The production report asset pack is optional. Capture and bundle review work offline without it.
        val reportDir = providers.gradleProperty("nova508.report6Dir").orNull
        val reportPin = providers.gradleProperty("nova508.report6Pins").orNull
        require((reportDir == null) == (reportPin == null))
        fields.put("REPORT6_PINS", BuildConfigField("String", "\"${reportPin.orEmpty()}\"", null))
        var reportMode = "production"
        var reportCorpus = false
        if (reportDir != null && reportPin != null) {
            require(reportPin.matches(Regex("[0-9a-f]{64}")))
            val pack = file(reportDir).canonicalFile
            require(pack.toPath().startsWith(File(System.getProperty("user.home"), "nova508_data").canonicalFile.toPath()))
            val assets = pack.resolve("assets")
            val native = pack.resolve("jniLibs")
            val expected = setOf("report6-pins.json", "report6/MANIFEST.json", "report6/model-Q4_K_M.gguf",
                "report6/embedding-Q4_K_M.gguf", "report6/entries.json", "report6/vectors.f32", "report6/PROMPT.json",
                "report6/QWEN-LICENSE.txt", "report6/EMBEDDING-LICENSE.txt", "report6/LLAMACPP-LICENSE.txt")
            fun regularFiles(dir: File) = dir.walkTopDown().onEnter {
                require(it.absoluteFile == it.canonicalFile)
                true
            }.filter { it.isFile }.map {
                require(it.absoluteFile == it.canonicalFile)
                it.relativeTo(dir).invariantSeparatorsPath
            }.toSet()
            require(regularFiles(native) == setOf("arm64-v8a/libnova508_report6.so", "arm64-v8a/libnova508_report6_cli.so"))
            val receipt = assets.resolve("report6-pins.json").readBytes()
            require(MessageDigest.getInstance("SHA-256").digest(receipt).joinToString("") { "%02x".format(it) } == reportPin)
            val pinValues = JsonSlurper().parse(receipt) as Map<*, *>
            reportMode = pinValues["mode"] as String
            require(reportMode in setOf("production", "internal_rehearsal"))
            val generationOnly = expected - setOf("report6/entries.json", "report6/vectors.f32",
                "report6/embedding-Q4_K_M.gguf", "report6/EMBEDDING-LICENSE.txt")
            val corpusPaths = pinValues["corpus_release_sha256"]?.let { hash ->
                val release = file("src/demo/assets/report6-corpus-release.json").readBytes()
                require(hash == MessageDigest.getInstance("SHA-256").digest(release).joinToString("") { "%02x".format(it) })
                reportCorpus = true
                val doc = JsonSlurper().parse(release) as Map<*, *>
                (doc["files"] as Map<*, *>).keys.map { "report6/corpus/$it" }.toSet()
            }.orEmpty()
            val assetPaths = regularFiles(assets)
            val lightPack = if (reportCorpus) {
                generationOnly + setOf("report6/embedding-Q4_K_M.gguf", "report6/EMBEDDING-LICENSE.txt")
            } else generationOnly
            require(assetPaths == expected + corpusPaths ||
                reportMode == "internal_rehearsal" && assetPaths == lightPack + corpusPaths)
            variant.androidResources.noCompress.add("gguf")
            variant.packaging.jniLibs.useLegacyPackaging.set(true)
            variant.packaging.jniLibs.keepDebugSymbols.add("**/libnova508_report6*.so")
            requireNotNull(variant.sources.jniLibs).addStaticSourceDirectory(native.absolutePath)
            requireNotNull(variant.sources.assets).addStaticSourceDirectory(assets.absolutePath)
        }

        require(demoVersionCode != "4" || reportDir != null && reportMode == "production" && reportCorpus) {
            "Demo versionCode 4 requires the complete production pack with corpus"
        }
        fields.put("REPORT6_MODE", BuildConfigField("String", "\"${reportMode}\"", null))
        fields.put("REPORT6_HAS_CORPUS", BuildConfigField("boolean", reportCorpus.toString(), null))

        val configuredDir = providers.gradleProperty("nova508.embedModelDir").orNull
        requireNotNull(variant.buildConfigFields).put("HAS_EMBEDDED_MODEL",
            BuildConfigField("boolean", (configuredDir != null).toString(), null))
        if (configuredDir != null) {
            require(configuredDir.isNotBlank()) { "nova508.embedModelDir is empty" }
            val approvedRoot = File(System.getProperty("user.home")).canonicalFile.resolve("nova508_data")
            val dir = file(configuredDir).canonicalFile
            require(dir != approvedRoot && dir.toPath().startsWith(approvedRoot.toPath())) {
                "nova508.embedModelDir must be below ~/nova508_data/"
            }
            val (_, sidecar) = StageDemoEmbeddedModel.modelFiles(dir)
            val doc = JsonSlurper().parse(sidecar) as Map<*, *>
            val modelId = doc["model_id"] as? String
            require(!modelId.isNullOrBlank()) { "Embedded model sidecar needs a model_id" }
            variant.outputs.forEach { it.versionName.set("$appVersionName-$modelId$displaySuffix") }

            val stageEmbedded = tasks.register<StageDemoEmbeddedModel>("stageDemoEmbeddedModel") {
                modelDirectory.set(dir)
                this.modelId.set(modelId)
                assetsDirectory.set(layout.buildDirectory.dir("demoEmbeddedModel/assets"))
            }
            requireNotNull(variant.sources.assets).addGeneratedSourceDirectory(stageEmbedded, StageDemoEmbeddedModel::assetsDirectory)
            tasks.matching { it.name == "testDemoUnitTest" }.configureEach { dependsOn(stageEmbedded) }
        } else if (threshold != null || nmsIou != null || livePreview != null) {
            variant.outputs.forEach { it.versionName.set(appVersionName + displaySuffix) }
        }
    }
}

// EventGoldenV02ProducerTest는 -Pnova508.eventGoldenOut=<폴더>와 -Pnova508.producerCommit=<40자>를
// 받았을 때만 fixture를 파일로 쓴다. 기본 시험은 메모리에서 구조를 확인한다.
tasks.withType<Test>().configureEach {
    for (key in listOf("nova508.eventGoldenOut", "nova508.producerCommit")) {
        providers.gradleProperty(key).orNull?.let { systemProperty(key, it) }
    }
    if (name == "testDemoUnitTest") {
        systemProperty("nova508.demoBundle", layout.buildDirectory.dir("demoBundle").get().asFile.absolutePath)
        systemProperty("nova508DemoDefaultThreshold", providers.gradleProperty("nova508DemoDefaultThreshold").getOrElse("70"))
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

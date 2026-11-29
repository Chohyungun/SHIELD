package org.nova508.ondevice.model

import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.events.InspectionEvent
import java.io.File
import java.security.MessageDigest

/**
 * 산출물별 sidecar(게이트 C2) 와 모델 식별 4요소(게이트 X1). export/manifest.py 와 같은 사상:
 * sidecar → 측정 header model 블록 → 사건 model 블록.
 *
 * 판 1: 측정 전용(사건 없음). `output.coords ∈ {input_pixels, normalized}`.
 * 판 2(검증 규칙): 사건 v0.2 를 만들 수 있는 판. 모델을 열기 전에 아래를 확인하고 하나라도 어긋나면 거부한다.
 * - `output.box_units ∈ {input_px, normalized_input}`(없거나 밖이면 거부, `coords` 와 함께 있으면 거부)
 * - `input.frame == exif_applied`, `model_io == {version: v0.1, geometry_golden_sha256: 기하 골든 v0.1}`
 * - `output.kind == raw`, `shape == [1, 4+nc, A]`, A = (H/8)(W/8)+(H/16)(W/16)+(H/32)(W/32), nc == classes 수,
 *   classes index 가 0..nc-1 순서(끝단 NMS 모델 `[1, 300, 6]` 등은 여기서 걸린다)
 * - 등록 맵([ClassMaps])이면: `class_map_sha256` · classes 의 category_id · nc 가 등록 행과 같아야 한다.
 *   미등록 맵(예: M507)은 거부하지 않고 측정만 한다(사건 0, [eventsDisabledReason]).
 */
class ModelSidecar(val json: JSONObject) {
    val sidecarVersion: Int = json.getInt("sidecar_version").also { v ->
        require(v == 1 || v == 2) { "unsupported sidecar_version $v" }
    }
    val modelId: String = json.getString("model_id")
    val modelVersion: String = json.getString("model_version")
    val artifactSha256: String = json.getString("artifact_sha256")
    val classMapVersion: String = json.getString("class_map_version")
    val artifactFile: String = json.getString("artifact_file")
    val precision: String = json.getString("precision")
    val contractVersion: String = json.getString("contract_version")
    val inputH: Int = json.getJSONObject("input").getInt("h")
    val inputW: Int = json.getJSONObject("input").getInt("w")
    val inputDtype: String = json.getJSONObject("input").getString("dtype")
    val outputKind: String = json.getJSONObject("output").getString("kind")
    /** 후처리 좌표 단위(input_pixels · normalized). 판 2 는 box_units 에서, 판 1 은 coords 에서. */
    val outputCoords: String = json.getJSONObject("output").let { out ->
        if (sidecarVersion == 2) {
            require(!out.has("coords")) { "sidecar v2 must not carry output.coords" }
            val units = out.getString("box_units")
            BOX_UNITS[units] ?: throw IllegalArgumentException("unsupported box_units: $units")
        } else {
            // 판 1: coords 만(기본값 없음, box_units 와 함께 있으면 거부) — export/manifest.py output_coords 와 같은 판정
            require(out.has("coords") && !out.has("box_units")) { "sidecar v1 output needs coords and no box_units" }
            out.getString("coords").also { coords ->
                require(coords in setOf("input_pixels", "normalized")) { "unsupported output coords: $coords" }
            }
        }
    }
    val outputShape: List<Int> = json.getJSONObject("output").getJSONArray("shape").let { a -> List(a.length()) { a.getInt(it) } }
    val numClasses: Int = json.getJSONArray("classes").length()

    init {
        if (sidecarVersion == 2) checkV2()
    }

    private fun checkV2() {
        val inp = json.getJSONObject("input")
        require(inp.optString("frame") == "exif_applied") { "sidecar v2 input.frame must be exif_applied" }
        val io = json.getJSONObject("model_io")
        require(io.getString("version") == MODEL_IO_VERSION && io.getString("geometry_golden_sha256") == GEOMETRY_GOLDEN_SHA256) {
            "sidecar v2 model_io must be $MODEL_IO_VERSION / geometry golden ${GEOMETRY_GOLDEN_SHA256.take(8)}…"
        }
        require(outputKind == "raw") { "sidecar v2 output.kind $outputKind (raw only)" }
        require(outputShape == listOf(1, 4 + numClasses, anchors(inputH, inputW))) {
            "sidecar v2 output.shape $outputShape != [1, ${4 + numClasses}, ${anchors(inputH, inputW)}]"
        }
        val classes = json.getJSONArray("classes")
        for (i in 0 until classes.length()) {
            val c = classes.getJSONObject(i)
            require(c.getInt("index") == i && !c.has("class_id")) { "sidecar v2 classes[$i] must be {index: $i, category_id, …}" }
            c.getInt("category_id")
        }
        require(json.getString("class_map_sha256").matches(Regex("^[0-9a-f]{64}$"))) { "class_map_sha256" }
    }

    /** sidecar classes 의 category_id 목록(판 2). */
    fun categoryIds(): List<Int> {
        val a = json.getJSONArray("classes")
        return List(a.length()) { a.getJSONObject(it).getInt("category_id") }
    }

    /**
     * 사건에 쓸 등록 맵. 판 1 · 미등록 맵이면 null(측정만). 등록 맵인데 sha · 행 · nc 가 다르면 거부(모델을 열지 않는다).
     */
    fun classMapForEvents(): ClassMap? {
        if (sidecarVersion != 2) return null
        val map = ClassMaps.lookup(classMapVersion) ?: return null
        check(json.getString("class_map_sha256") == map.fileSha256) {
            "class_map_sha256 differs from registered $classMapVersion"
        }
        check(numClasses == map.nc && categoryIds() == map.categoryIds) {
            "sidecar classes ${categoryIds()} != registered $classMapVersion ${map.categoryIds}"
        }
        return map
    }

    /** 사건을 만들지 않는 사유(header events.disabled). 만들면 null. */
    fun eventsDisabledReason(): String? = when {
        sidecarVersion != 2 -> "sidecar_v1_measure_only"
        ClassMaps.lookup(classMapVersion) == null -> "unregistered_class_map"
        else -> null
    }

    fun threshold(key: String): Double = json.getJSONObject("thresholds").getDouble(key)

    fun identity(): List<String> = listOf(modelId, modelVersion, artifactSha256, classMapVersion)

    fun headerModelBlock(fileBytes: Long): JSONObject = JSONObject()
        .put("model_id", modelId).put("model_version", modelVersion)
        .put("artifact_sha256", artifactSha256).put("class_map_version", classMapVersion)
        .put("file", artifactFile).put("bytes", fileBytes).put("precision", precision)
        .put("contract_version", contractVersion)
        .put("input_hw", JSONArray(listOf(inputH, inputW))).put("output_kind", outputKind)

    /** 파일의 sha256 이 sidecar 와 다르면 예외 — 앱은 그 모델을 열지 않는다. */
    fun verify(file: File) {
        val actual = sha256(file)
        if (actual != artifactSha256) {
            throw IllegalStateException("${file.name}: sha256 ${actual.take(12)}… != sidecar ${artifactSha256.take(12)}…")
        }
    }

    companion object {
        val D_DELEGATES = setOf("nnapi", "gpu", "cpu", "other")
        const val MODEL_IO_VERSION = "v0.1"
        const val GEOMETRY_GOLDEN_SHA256 = "c803ae7bd8b01cde3a91338d7fa1d82a71de6a99825536138a454ef98ae554f1"
        val BOX_UNITS = mapOf("input_px" to "input_pixels", "normalized_input" to "normalized")

        /** raw 출력 앵커 수(model_io v0.1 §6). */
        fun anchors(h: Int, w: Int): Int = listOf(8, 16, 32).sumOf { (h / it) * (w / it) }

        fun parse(text: String) = ModelSidecar(JSONObject(text))

        fun sha256(file: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { s ->
                val buf = ByteArray(1 shl 16)
                while (true) {
                    val n = s.read(buf)
                    if (n < 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }

        fun dPrecision(precision: String) = if (precision.startsWith("int8")) "int8" else precision

        /** D 스키마 v0 model 블록. input_size = [w, h]. */
        fun eventModelBlock(header: JSONObject, runtime: String, delegate: String): JSONObject {
            require(delegate in D_DELEGATES) { "delegate $delegate not in D schema v0" }
            val hw = header.getJSONArray("input_hw")
            return JSONObject()
                .put("model_id", header.getString("model_id"))
                .put("model_version", header.getString("model_version"))
                .put("artifact_sha256", header.getString("artifact_sha256"))
                .put("class_map_version", header.getString("class_map_version"))
                .put("precision", dPrecision(header.getString("precision")))
                .put("input_size", JSONArray(listOf(hw.getInt(1), hw.getInt(0))))
                .put("runtime", runtime).put("delegate", delegate)
        }

        /** 사건 v0.2 model 블록(타입 있는 값). [eventModelBlock] 의 사상을 그대로 옮긴다. */
        fun eventModelRef(block: JSONObject): InspectionEvent.ModelRef {
            val size = block.getJSONArray("input_size")
            return InspectionEvent.ModelRef(
                modelId = block.getString("model_id"), modelVersion = block.getString("model_version"),
                artifactSha256 = block.getString("artifact_sha256"), precision = block.getString("precision"),
                inputW = size.getInt(0), inputH = size.getInt(1), runtime = block.getString("runtime"),
                delegate = block.getString("delegate"), classMapVersion = block.getString("class_map_version"),
            )
        }
    }
}

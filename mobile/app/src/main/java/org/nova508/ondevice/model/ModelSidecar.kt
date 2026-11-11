package org.nova508.ondevice.model

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest

/**
 * 산출물별 sidecar(검증 항목) 와 모델 식별 4요소(게이트 X1). export/manifest.py 와 같은 사상:
 * sidecar → 측정 header model 블록 → 서버 이벤트 스키마 v0 model 블록.
 */
class ModelSidecar(val json: JSONObject) {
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
    val outputCoords: String = json.getJSONObject("output").getString("coords").also { coords ->
        require(coords in setOf("input_pixels", "normalized")) { "unsupported output coords: $coords" }
    }
    val outputShape: List<Int> = json.getJSONObject("output").getJSONArray("shape").let { a -> List(a.length()) { a.getInt(it) } }
    val numClasses: Int = json.getJSONArray("classes").length()

    fun classId(index: Int): Int = json.getJSONArray("classes").getJSONObject(index).getInt("class_id")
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

        /** 서버 스키마 v0 model 블록. input_size = [w, h]. */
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
    }
}

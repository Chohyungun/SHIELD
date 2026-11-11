package org.nova508.ondevice.inference

import android.os.SystemClock
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import org.json.JSONObject
import org.nova508.ondevice.model.ModelSidecar
import java.io.File
import kotlin.math.roundToInt

/**
 * LiteRT 2.3.0 CompiledModel 실행기. 요청 가속기(cpu · gpu · npu) 로 만들고, 실패하면 CPU 로 fallback 하며
 * 사유를 남긴다. GPU 가 일부 연산만 맡는 부분 위임은 이 API 로 보이지 않으므로 logcat 을 Mac 도구가 모은다.
 * 입력이 int8 이면 sidecar 의 scale/zero_point 로 양자화하고, 출력이 int8 이면 역양자화한다.
 */
class LiteRtDetector(modelFile: File, private val sidecar: ModelSidecar, val requested: String) : AutoCloseable {
    val applied: String
    val fallbackReason: String?
    val createMs: Double
    private val model: CompiledModel
    private val inputs: List<TensorBuffer>
    private val outputs: List<TensorBuffer>
    private val inQuant = sidecar.json.getJSONObject("input").optJSONObject("quant")
    private val outQuant = sidecar.json.getJSONObject("output").optJSONObject("quant")
    private val int8Buf: ByteArray?

    init {
        val t0 = SystemClock.elapsedRealtimeNanos()
        val acc = when (requested) {
            "gpu" -> Accelerator.GPU
            "npu" -> Accelerator.NPU
            else -> Accelerator.CPU
        }
        var reason: String? = null
        var m: CompiledModel? = null
        try {
            m = CompiledModel.create(modelFile.absolutePath, CompiledModel.Options(acc))
        } catch (e: Exception) {
            reason = "${e.javaClass.simpleName}: ${e.message}"
        }
        if (m == null) m = CompiledModel.create(modelFile.absolutePath, CompiledModel.Options(Accelerator.CPU))
        model = m
        applied = if (reason == null) requested else "cpu"
        fallbackReason = reason
        inputs = model.createInputBuffers()
        outputs = model.createOutputBuffers()
        createMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
        int8Buf = if (inQuant != null) ByteArray(sidecar.inputH * sidecar.inputW * 3) else null
    }

    fun run(nhwc: FloatArray): FloatArray {
        if (inQuant != null) {
            val scale = inQuant.getDouble("scale")
            val zp = inQuant.getInt("zero_point")
            val buf = int8Buf!!
            for (i in nhwc.indices) buf[i] = ((nhwc[i] / scale).roundToInt() + zp).coerceIn(-128, 127).toByte()
            inputs[0].writeInt8(buf)
        } else {
            inputs[0].writeFloat(nhwc)
        }
        model.run(inputs, outputs)
        if (outQuant == null) return outputs[0].readFloat()
        val scale = outQuant.getDouble("scale")
        val zp = outQuant.getInt("zero_point")
        val raw = outputs[0].readInt8()
        return FloatArray(raw.size) { ((raw[it] - zp) * scale).toFloat() }
    }

    fun info(): JSONObject = JSONObject().put("runtime", "litert").put("litert_android", "2.3.0")
        .put("api", "CompiledModel").put("accelerator_requested", requested).put("accelerator_create_ok", applied)
        .put("fallback_reason", fallbackReason ?: JSONObject.NULL).put("create_ms", createMs)
        .put("note", "create 성공 ≠ 실제 실행 가속기(NPU 요청이 XNNPACK 으로 돈 사례) — delegation.json(logcat) 참조")

    override fun close() {
        inputs.forEach { it.close() }
        outputs.forEach { it.close() }
        model.close()
    }
}

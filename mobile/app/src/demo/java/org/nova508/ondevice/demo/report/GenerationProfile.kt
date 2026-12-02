package org.nova508.ondevice.demo.report

import org.json.JSONObject

internal enum class GenerationMode(val wire: String) {
    PRODUCTION("production"), REHEARSAL("internal_rehearsal");

    fun forStorage(block: JSONObject): JSONObject = if (this == PRODUCTION) block else
        JSONObject().put("rehearsal", true).put("transport_allowed", false).put("explanation", block)

    fun forDisplay(stored: JSONObject?): JSONObject? {
        if (stored == null) return null
        if (this == PRODUCTION) return stored.takeUnless { it.has("rehearsal") || it.has("transport_allowed") || it.has("explanation") }
        return if (stored.opt("rehearsal") == true && stored.opt("transport_allowed") == false)
            stored.optJSONObject("explanation") else null
    }

    companion object {
        fun parse(value: String) = values().single { it.wire == value }
    }
}

/** The signed demo asset is shared with both host-side packaging tools. Never trust a model's self-reported ID. */
internal class GenerationProfile(pins: JSONObject) {
    val modelId = pins.getString("model_id")
    private val modelRevision = pins.getString("generation_revision")
    val runtimeRevision = pins.getString("runtime_revision")
    private val contract = pins.getString("contract_sha256")

    fun verify(manifest: JSONObject, mode: GenerationMode) {
        val gen = manifest.getJSONObject("generation")
        val run = requireNotNull(gen.opt("sft_run_id") as? String)
        require(manifest.getString("contract_sha256") == contract && manifest.getString("runtime_revision") == runtimeRevision &&
            manifest.getString("generation_revision") == modelRevision && gen.getString("model_id") == modelId &&
            manifest.getString("mode") == mode.wire && run.isNotBlank() &&
            run.startsWith("rehearsal-") == (mode == GenerationMode.REHEARSAL))
        require(hashPattern.matches(gen.getString("gguf_sha256")) && hashPattern.matches(gen.getString("prompt_template_sha")))
    }

    fun permitsUsb(mode: GenerationMode, block: JSONObject?): Boolean {
        if (mode != GenerationMode.PRODUCTION) return false
        if (block == null) return true
        if (block.has("rehearsal") || block.has("transport_allowed") || block.has("explanation")) return false
        val gen = block.optJSONObject("generator") ?: return block.optString("status") == "failed"
        val run = gen.opt("sft_run_id") as? String ?: return false
        return gen.optString("model_id") == modelId && run.isNotBlank() && !run.startsWith("rehearsal-") &&
            hashPattern.matches(gen.optString("gguf_sha256")) && hashPattern.matches(gen.optString("prompt_template_sha"))
    }
}

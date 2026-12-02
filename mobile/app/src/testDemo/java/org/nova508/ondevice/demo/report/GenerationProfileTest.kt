package org.nova508.ondevice.demo.report

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class GenerationProfileTest {
    private val pins = JSONObject().put("model_id","new-model").put("generation_revision","new-revision")
        .put("contract_sha256","f".repeat(64)).put("runtime_revision","new-runtime")
    private val profile = GenerationProfile(pins)
    private val gen = JSONObject().put("model_id","new-model").put("sft_run_id","final-1")
        .put("gguf_sha256","a".repeat(64)).put("prompt_template_sha","b".repeat(64))
    private fun manifest() = JSONObject(pins.toString()).put("generation",gen).put("mode","production")
    @Test fun refusesOldGeneratorRevisionRuntimeAndMode() {
        for (key in listOf("generation_revision","runtime_revision","contract_sha256","mode")) {
            assertThrows(IllegalArgumentException::class.java) { profile.verify(manifest().put(key,"old"),GenerationMode.PRODUCTION) }
        }
        profile.verify(manifest(),GenerationMode.PRODUCTION)
        gen.put("model_id","old-model")
        assertThrows(IllegalArgumentException::class.java) { profile.verify(manifest(),GenerationMode.PRODUCTION) }
    }
    @Test fun rehearsalIsLocalOnlyEvenWithIncompleteUploadOrForgedEnvelope() {
        gen.put("sft_run_id","rehearsal-1")
        profile.verify(manifest().put("mode","internal_rehearsal"),GenerationMode.REHEARSAL)
        assertThrows(IllegalArgumentException::class.java) { profile.verify(manifest(),GenerationMode.PRODUCTION) }
        val block = JSONObject().put("generator",gen).put("status","ok")
        val local = GenerationMode.REHEARSAL.forStorage(block)
        assertTrue(local.getBoolean("rehearsal"))
        assertFalse(local.getBoolean("transport_allowed"))
        assertSame(block,GenerationMode.REHEARSAL.forDisplay(local))
        assertNull(GenerationMode.PRODUCTION.forDisplay(local))
        assertNull(GenerationMode.REHEARSAL.forDisplay(JSONObject(local.toString()).put("rehearsal", "true")))
        for (mode in GenerationMode.values()) {
            assertFalse(profile.permitsUsb(mode,local))
            assertFalse(profile.permitsUsb(mode,block))
        }
        assertFalse(profile.permitsUsb(GenerationMode.REHEARSAL,null))
        gen.put("sft_run_id","final-1")
        assertTrue(profile.permitsUsb(GenerationMode.PRODUCTION,block))
        assertFalse(profile.permitsUsb(GenerationMode.PRODUCTION,local))
    }
}

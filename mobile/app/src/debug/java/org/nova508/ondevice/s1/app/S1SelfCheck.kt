package org.nova508.ondevice.s1.app

import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.inference.S1ReplayDetector
import org.nova508.ondevice.model.ClassMaps
import org.nova508.ondevice.s1.explain.CancelToken
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.pipeline.RecordStore
import org.nova508.ondevice.session.EventAssembly
import java.time.Instant
import java.time.ZoneOffset
import java.util.UUID

/** debug 전용 합성 연결 점검. 정본 대조 자료를 APK에 넣거나 실영상 · 실모델 결과로 세지 않는다. */
object S1SelfCheck {
    const val SOURCE = "[합성] 자체점검 입력 · 실제 프레임 아님"

    fun run(session: S1Session.Enabled, replay: S1ReplayDetector, store: RecordStore, clock: () -> String,
        platform: String, freeBytes: () -> Long, cancel: CancelToken): JSONObject {
        val rows = JSONArray()
        var pass = 0
        val s = EventAssembly.SessionFacts("synthetic", "SYN-selfcheck", "SYN-selfcheck", "SYN-debug", "synthetic",
            "SYN-zone", "SYN-selfcheck", replay.modelRef(), replay.postprocess)
        for ((i, f) in replay.frames.withIndex()) for (preset in session.stubs.presets) {
            if (cancel.poll()) break
            val id = UUID.randomUUID().toString()
            val p = (preset["preset_id"] as JStr).value
            val frame = EventAssembly.FrameFacts(Instant.EPOCH, ZoneOffset.UTC, i.toLong(), f.id, f.width, f.height, "0".repeat(64), 1)
            val body = (EventAssembly.build(id, s, frame, f.detections, ClassMaps.E01_SCRATCH_NC1_V1, f.holds)
                as EventAssembly.Outcome.Built).body.toByteArray(Charsets.UTF_8)
            val outcome = S1Pipeline.run(AnalysisInput(id, body, ContextChoice.Preset(p), UUID.randomUUID().toString()),
                PipelineEnv(session, store, clock, platform, if (platform == "jvm_test") "test_process" else "app_process",
                    SOURCE, freeBytes, cancel))
            val receipts = store.receipts(outcome.requestId)
            var ok = false
            if (outcome is AnalysisOutcome.Recorded) {
                val stored = store.readRecord(outcome.requestId)
                if (stored != null) {
                    val v = Screen.stored(stored, receipts, store::readBlob, false, session.recordSchemas)
                    ok = v.state == Screen.of(outcome, receipts, false) && v.state.storage == Screen.SAVED &&
                        v.state.explanation in setOf(Screen.DONE, Screen.TEMPLATE)
                }
            }
            if (ok) pass++
            val state = Screen.of(outcome, receipts, false)
            rows.put(JSONObject().put("input", f.id).put("preset", p).put("request_id", outcome.requestId)
                .put("pass", ok).put("explanation", state.explanation).put("storage", state.storage)
                .put("code", state.code ?: JSONObject.NULL).put("stage", state.stage ?: JSONObject.NULL))
        }
        return JSONObject().put("schema", "nova508.c.s1-selfcheck.v1").put("source", SOURCE).put("platform", platform)
            .put("kind", "synthetic_connection_invariants_not_oracle_comparison").put("total", rows.length()).put("pass", pass)
            .put("cancelled", cancel.poll()).put("rows", rows)
    }
}

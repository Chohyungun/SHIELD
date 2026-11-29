package org.nova508.ondevice.s1.app

import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.s1.contract.S1Pins
import org.nova508.ondevice.s1.contract.PhoneContract
import org.nova508.ondevice.s1.pipeline.RecordStore

/** 사건 큐 쓰기 뒤의 비동기 연결. 비활성 · 분석 실패가 검출과 사건 저장으로 전파되지 않는다. */
class S1SessionWork(
    private val session: S1Session,
    private val store: RecordStore?,
    private val readBody: (String) -> ByteArray?,
    private val clock: () -> String,
    private val platform: String,
    private val freeBytes: () -> Long,
    private val note: (eventId: String?, kind: String, code: String?, stage: String?, detail: String?) -> Unit,
    private val onOutcome: (AnalysisOutcome) -> Unit = {},
    capacity: Int = AnalysisWorker.CAPACITY,
    graceMillis: Long = AnalysisWorker.GRACE_MILLIS,
) {
    private val counts = linkedMapOf<String, Long>()
    private var elapsedNs = 0L
    private var stopping = false
    private val worker = if (session is S1Session.Enabled && store != null) AnalysisWorker(capacity, graceMillis,
        onFailure = { id, t -> record(id, "job_failed", AnalysisWorker.JOB_FAILED, "analysis", t.javaClass.simpleName) },
        job = { id, cancel ->
            val start = System.nanoTime()
            try {
                val input = AnalysisRequests.fresh(id, ContextChoice.Preset("E01-missing"), null, readBody)
                val result = S1Pipeline.run(input, PipelineEnv(session, store, clock, platform,
                    if (platform == "jvm_test") "test_process" else "app_process", S1Pipeline.REPLAY_SOURCE, freeBytes, cancel))
                when (result) {
                    is AnalysisOutcome.Diagnostic -> record(id,
                        if (result.code == SpaceGuard.LOW_SPACE) "skipped_low_space" else "diagnostic", result.code, result.stage, result.detail)
                    is AnalysisOutcome.Recorded -> {
                        count("terminal.${result.terminalState}")
                        val code = (result.firstError?.get("code") as? org.nova508.ondevice.s1.json.JStr)?.value
                        val stage = (result.firstError?.get("stage") as? org.nova508.ondevice.s1.json.JStr)?.value
                        if (stage == "admission" || stage == "parse") count("admission.$code")
                        val receipts = try { store.receipts(result.requestId) } catch (_: Exception) { count("receipt_read_fail"); emptyList() }
                        for (r in receipts) count("${r.operation}.${r.result}")
                        result.storageFailure?.let { failure ->
                            record(id, "store_failed", failure.code, "store", "${failure.ref}: ${failure.detail}")
                            if (receipts.none { it.operation == "readback" && it.result == "fail" }) count("readback.fail")
                            if (failure.receiptWriteFailed) count("receipt_write_fail")
                        }
                    }
                }
                onOutcome(result)
            } finally { synchronized(this) { elapsedNs += System.nanoTime() - start } }
        }) else null

    @Synchronized private fun count(key: String) { counts[key] = (counts[key] ?: 0) + 1 }

    private fun record(id: String?, kind: String, code: String?, stage: String?, detail: String?) {
        count(kind)
        if (code != null) count("code.$code")
        try { note(id, kind, code, stage, detail) } catch (_: Exception) { count("session_event_write_fail") }
    }

    /** enqueue가 성공한 사건만 넘긴다. 거부 · 중복 삽입에서는 읽기나 분석을 하지 않는다. */
    @Synchronized fun afterEnqueue(stored: Boolean, eventId: String): Boolean {
        if (!stored) return false
        if (stopping) { record(eventId, AnalysisWorker.SKIPPED_SESSION_END, null, null, null); return false }
        if (worker == null) {
            val d = session as? S1Session.Disabled
            record(eventId, "skipped_disabled", d?.code, d?.stage, d?.detail)
            return false
        }
        if (!worker.offer(eventId)) { record(eventId, AnalysisWorker.SKIPPED_BACKLOG, null, null, null); return false }
        count("offered")
        return true
    }

    fun stop() {
        synchronized(this) { stopping = true }
        for (id in worker?.stop().orEmpty()) record(id, AnalysisWorker.SKIPPED_SESSION_END, null, null, null)
    }

    fun closeWhenFinished(close: () -> Unit) { worker?.whenTerminated(close) ?: close() }

    fun header(replayBytes: Int): JSONObject {
        fun json(v: org.nova508.ondevice.s1.json.JObj) = JSONObject(PhoneContract.canonicalBytes(v).toString(Charsets.UTF_8))
        val enabled = session as? S1Session.Enabled
        val disabled = session as? S1Session.Disabled
        // 이 세션의 조합이 신뢰하는 값. 열리지 못한 세션은 앱이 고르는 기본 조합의 값을 적는다.
        val choice = enabled?.contract?.choice ?: ActiveContract.DEFAULT
        val trusted = ActiveContract.trusted(choice)
        return JSONObject().put("enabled", worker != null).put("event_source", S1Pipeline.REPLAY_SOURCE)
            .put("badge", Screen.BADGE).put("precision_note", Screen.REPLAY_NOTE).put("measurement_eligible", false)
            .put("code", disabled?.code ?: JSONObject.NULL).put("stage", disabled?.stage ?: JSONObject.NULL)
            .put("checks", JSONArray(session.rows.map { r -> JSONObject().put("id", r.id).put("result", r.result)
                .put("code", r.code ?: JSONObject.NULL).put("stage", r.stage ?: JSONObject.NULL) }))
            .put("knowledge_version", S1Pins.BUNDLE_KNOWLEDGE_VERSION)
            .put("bundle_pin", json(S1Pins.bundlePin)).put("class_map_pin", json(S1Pins.classMapPin))
            .put("generation_pin", json(S1Pins.generationPin)).put("retrieval_pin", json(S1Pins.retrievalPin(trusted.retrievalConfigSha256)))
            .put("fixture_pin", JSONObject().put("manifest_sha256", S1Pins.STUB_SET_SHA256))
            .put("assets_bytes", enabled?.let { it.assetBytes + replayBytes } ?: JSONObject.NULL)
            .put("validator_artifact_sha256", trusted.validatorSha256).put("validator_identity_kind", "source_set_not_apk_or_dex")
            .put("record_version", trusted.edition.recordVersion).put("validator_contract_ref", trusted.edition.validatorContractRef)
            .put("profile", S1Pins.STUB_PROFILE).put("case_count", enabled?.stubs?.cases?.size ?: 0)
            .put("queue_capacity", AnalysisWorker.CAPACITY).put("platform", platform)
    }

    @Synchronized fun footer(): JSONObject = JSONObject().put("counts", JSONObject(counts.toMap()))
        .put("analysis_elapsed_ns", elapsedNs).put("timing_note", "synthetic_stub_processing_not_model_latency")
        .put("unfinished", worker != null && !worker.terminated).put("event_source", S1Pipeline.REPLAY_SOURCE)
        .put("measurement_eligible", false).put("server_send", false)
}

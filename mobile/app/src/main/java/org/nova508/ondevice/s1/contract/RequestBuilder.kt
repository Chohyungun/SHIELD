package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.RequestCheck
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr

/** context 한 칸(L `{value, origin}`). 사람이 입력하지 않은 칸은 `value = null`, `origin = unknown`. */
data class ContextCell(val value: String?, val origin: String) {
    companion object {
        val UNKNOWN = ContextCell(null, "unknown")
        fun human(value: String) = ContextCell(value, "human")
    }
}

/**
 * 내부 요청 `nova508.phone_analysis.proposal.v1`(닫힌 12키) 생산 — 미니스펙 §6-1.
 * observations · hold 는 snapshot 바이트를 다시 읽어 token 그대로 옮긴다(수 lexeme 보존). 판정은 하지 않는다 —
 * 검사는 admission 의 [RequestCheck.request] 가 한다. context 는 6키 모두 쓴다(미입력은 unknown).
 */
object RequestBuilder {
    fun build(
        requestId: String,
        snapshotRaw: ByteArray,
        task: String,
        question: String,
        context: Map<String, ContextCell>,
        bundleManifestSha256: String,
        approvalPolicyRef: String,
        generationConfigSha256: String,
    ): ByteArray {
        val snap = LJson.read(snapshotRaw) as JObj
        val cells = RequestCheck.CONTEXT.sorted().map { key ->
            val c = context[key] ?: ContextCell.UNKNOWN
            key to J.obj("value" to (c.value?.let { JStr(it) } ?: JNull), "origin" to JStr(c.origin))
        }
        require(context.keys.all { it in RequestCheck.CONTEXT }) { "등록되지 않은 context 키" }
        val req = J.obj(
            "schema_version" to JStr(org.nova508.ondevice.s1.S1Versions.REQUEST),
            "request_id" to JStr(requestId),
            "event_id" to snap["event_id"]!!,
            "task" to JStr(task),
            "question" to JStr(question),
            "event_snapshot_sha256" to JStr(Hex.sha256(snapshotRaw)),
            "observations" to snap["observations"]!!,
            "hold" to snap["hold"]!!,
            "context" to J.obj(cells),
            "evidence_policy" to JStr("synthetic_fixture"),
            "bundle_ref" to J.obj(
                "manifest_sha256" to JStr(bundleManifestSha256),
                "approval_policy_ref" to JStr(approvalPolicyRef),
                "synthetic" to JBool(true),
            ),
            "generation_config_sha256" to JStr(generationConfigSha256),
        )
        return PhoneContract.canonicalBytes(req)
    }
}

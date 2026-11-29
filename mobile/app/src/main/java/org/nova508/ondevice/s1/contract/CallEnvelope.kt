package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.explain.BundleFacts
import org.nova508.ondevice.s1.explain.ClassMapArg
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.core_r2.RequestCheckR2
import org.nova508.ondevice.s1.explain.RequestCheck
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue

/** admission 통과 결과(L `admit` 반환 dict). */
data class Admitted(
    val requestId: String,
    val eventId: String,
    val eventBodyBytesSha256: String,
    val snapshotSha256: String,
    val requestSha256: String,
)

/** admission v0.2 의 결과: 통과, 또는 몇 번째 단계(1~15)에서 어떤 실패로 거부됐는지(L `AdmissionRejection.step`). */
sealed class AdmissionOutcome {
    class Accepted(val admitted: Admitted) : AdmissionOutcome()
    class Rejected(val step: Int, val failure: StrictFailure) : AdmissionOutcome() {
        /** 봉투 신원 단계(4 request_id UUID · 5 부모 UUID · 부모 = 자기 · 6 재사용): 이 request_id 로 레코드를 만들 수 없다. */
        val identity: Boolean get() = step in CallEnvelope.IDENTITY_STEPS
    }
}

/**
 * 호출 봉투 `nova508.llm.s1-call.v0.2` 생산(미니스펙 §6-1)과 admission v0.2(언어모델 5a4f1ae `s1_phone_contract_v02.admit`, L 설계 §2.7).
 * artifact 바이트는 메모리의 `artifact_id → ByteArray` 표로 같은 호출에 넘긴다. artifact_id는 임의 내부 식별자다.
 * 이 생산 함수는 event/request/snapshot을 선택하지만 admission은 Ref에 적힌 실제 ID를 읽는다. 경로·URL이 아니다.
 * admission 은 순수 판정이다: ID 예약 · 묶음 적재를 하지 않는다(예약은 저장소가 원자적으로 한다, §9-3).
 */
object CallEnvelope {
    private const val STAGE = "admission"
    private val CALL_KEYS = setOf(
        "schema_version", "snapshot_profile", "request_id", "parent_request_id", "event_body", "request", "snapshot",
    ) + PhoneContract.PIN_NAMES
    val IDENTITY_STEPS = setOf(4, 5, 6)

    /** 이 생산 함수가 선택한 역할별 ID. 소비자는 다른 생산자의 ID를 이 규칙으로 추측하지 않는다. */
    fun artifactId(role: String) = if (role == "event_body") "event" else role

    fun artifactRef(artifactId: String, raw: ByteArray): JObj =
        J.obj("artifact_id" to JStr(artifactId), "sha256" to JStr(Hex.sha256(raw)), "size_bytes" to J.int(raw.size.toLong()))

    fun build(
        requestId: String,
        parentRequestId: String?,
        eventBody: ByteArray,
        request: ByteArray,
        snapshot: ByteArray,
        pins: TrustedPins,
    ): ByteArray {
        val call = J.obj(
            listOf(
                "schema_version" to JStr(S1Versions.CALL),
                "snapshot_profile" to JStr(S1Versions.SNAPSHOT_PROFILE),
                "request_id" to JStr(requestId),
                "parent_request_id" to (parentRequestId?.let { JStr(it) } ?: JNull),
                "event_body" to artifactRef(artifactId("event_body"), eventBody),
                "snapshot" to artifactRef(artifactId("snapshot"), snapshot),
                "request" to artifactRef(artifactId("request"), request),
            ) + pins.asJson().members,
        )
        return PhoneContract.canonicalBytes(call)
    }

    /** admission 에 넘길 artifact 표(역할 이름 → 바이트). */
    fun artifacts(eventBody: ByteArray, request: ByteArray, snapshot: ByteArray): Map<String, ByteArray> =
        mapOf(artifactId("event_body") to eventBody, artifactId("request") to request, artifactId("snapshot") to snapshot)

    private fun resolve(ref: JsonValue?, artifacts: Map<String, ByteArray>): ByteArray {
        ref as JObj
        val raw = artifacts[LJson.str(ref["artifact_id"])] ?: fail(LCode.INPUT_INVALID, "artifact bytes unavailable", STAGE)
        if (Hex.sha256(raw) != LJson.str(ref["sha256"]) ||
            raw.size.toBigInteger() != PhoneContract.integer(ref["size_bytes"], minimum = java.math.BigInteger.ZERO, stage = STAGE)
        ) {
            fail(LCode.BUNDLE_HASH_MISMATCH, "artifact bytes/hash/size mismatch", STAGE)
        }
        return raw
    }

    /** [evaluate] 를 부르고 거부면 그 실패를 던진다. */
    fun admit(
        callRaw: ByteArray,
        artifacts: Map<String, ByteArray>,
        trustedPins: JsonValue?,
        classMap: ClassMapArg,
        usedRequestIds: Set<String>,
        phoneCallSchema: ContractSchema,
        edition: RecordEdition = RecordEdition.V02,
    ): Admitted = when (val o = evaluate(callRaw, artifacts, trustedPins, classMap, usedRequestIds, phoneCallSchema, edition)) {
        is AdmissionOutcome.Accepted -> o.admitted
        is AdmissionOutcome.Rejected -> throw o.failure
    }

    /**
     * admission v0.2 15단계, 첫 실패만(L 설계 §2.7): 1 봉투 읽기(v1) → 2 닫힌 키 → 3 판본 · profile → 4 request_id UUID →
     * 5 부모 UUID · 부모 ≠ 자기 → 6 재사용 → 7 schema → 8 봉투 정규 바이트 → 9 artifact(event_body → request → snapshot, 각각 없음 →
     * 해시 · 크기) → 10 사건 읽기 · 투영 → 11 파생 = snapshot → 12 요청 읽기 · 정규 바이트 → 13 코어 request() → 14 내부 생성 pin →
     * 15 외부 신뢰 pin 다섯. 읽기 실패는 stage parse, 그 밖은 admission.
     */
    fun evaluate(
        callRaw: ByteArray,
        artifacts: Map<String, ByteArray>,
        trustedPins: JsonValue?,
        classMap: ClassMapArg,
        usedRequestIds: Set<String>,
        phoneCallSchema: ContractSchema,
        /** 13단계 요청 검사 본문의 판: v0.2 는 채택 코어(b23d8dc), v0.3 은 코어 r2(L `s1_phone_contract_v04.admit`). 봉투 판은 둘 다 v0.2 다. */
        edition: RecordEdition = RecordEdition.V02,
    ): AdmissionOutcome {
        var step = 0
        fun <T> at(n: Int, action: () -> T): T {
            step = n
            return action()
        }
        try {
            val parsed = at(1) { LJson.read(callRaw) }
            val call = at(2) { PhoneContract.closed(parsed, CALL_KEYS, STAGE) }
            at(3) {
                if (LJson.str(call["schema_version"]) != S1Versions.CALL || LJson.str(call["snapshot_profile"]) != S1Versions.SNAPSHOT_PROFILE) {
                    fail(LCode.UNSUPPORTED_VERSION, "unsupported call/profile", STAGE)
                }
            }
            at(4) { PhoneContract.uuid(call["request_id"], STAGE) }
            val requestId = (call["request_id"] as JStr).value
            at(5) {
                val parent = call["parent_request_id"]
                if (parent !is JNull) {
                    PhoneContract.uuid(parent, STAGE)
                    if ((parent as JStr).value == requestId) fail(LCode.CROSS_REQUEST_REF, "parent cannot be self", STAGE)
                }
            }
            at(6) { if (requestId in usedRequestIds) fail(LCode.UNKNOWN_ID, "request ID already used", STAGE) }
            at(7) { phoneCallSchema.validate(call, STAGE) }
            at(8) { if (!PhoneContract.canonicalBytes(call).contentEquals(callRaw)) fail(LCode.INPUT_INVALID, "call bytes are not canonical", STAGE) }
            val raw = at(9) { listOf("event_body", "request", "snapshot").associateWith { resolve(call[it], artifacts) } }
            val classMapPin = call["class_map_pin"] as JObj
            val derived = at(10) { SnapshotDeriver.derive(raw.getValue("event_body"), classMap, (classMapPin["name"] as JStr).value) }
            at(11) {
                if (!derived.contentEquals(raw.getValue("snapshot"))) fail(LCode.SNAPSHOT_HASH_MISMATCH, "snapshot is not the exact event projection", STAGE)
            }
            at(12) {
                val request = raw.getValue("request")
                if (!PhoneContract.canonicalBytes(LJson.read(request)).contentEquals(request)) fail(LCode.INPUT_INVALID, "request bytes are not canonical", STAGE)
            }
            val bundlePin = call["bundle_pin"] as JObj
            val req = at(13) {
                val facts = BundleFacts((bundlePin["manifest_sha256"] as JStr).value, (bundlePin["approval_policy_ref"] as JStr).value)
                when (edition) {
                    RecordEdition.V02 -> RequestCheck.request(raw.getValue("request"), raw.getValue("snapshot"), requestId, classMap, facts)
                    RecordEdition.V03 -> RequestCheckR2.request(raw.getValue("request"), raw.getValue("snapshot"), requestId, classMap, facts)
                }
            }
            at(14) {
                val generationPin = call["generation_pin"] as JObj
                if (LJson.str(req["generation_config_sha256"]) != LJson.str(generationPin["policy_sha256"])) {
                    fail(LCode.BUNDLE_HASH_MISMATCH, "inner generation pin mismatch", STAGE)
                }
            }
            at(15) {
                if (trustedPins !is JObj || trustedPins.keys != PhoneContract.PIN_NAMES.toSet() ||
                    PhoneContract.PIN_NAMES.any { !PhoneContract.equal(call[it], trustedPins[it]) }
                ) {
                    fail(LCode.BUNDLE_HASH_MISMATCH, "external application pin mismatch", STAGE)
                }
            }
            return AdmissionOutcome.Accepted(
                Admitted(
                    requestId = requestId,
                    eventId = (req["event_id"] as JStr).value,
                    eventBodyBytesSha256 = Hex.sha256(raw.getValue("event_body")),
                    snapshotSha256 = Hex.sha256(derived),
                    requestSha256 = Hex.sha256(raw.getValue("request")),
                ),
            )
        } catch (e: StrictFailure) {
            return AdmissionOutcome.Rejected(step, e.restaged(STAGE))
        }
    }
}

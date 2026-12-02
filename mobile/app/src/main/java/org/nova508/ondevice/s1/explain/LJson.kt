package org.nova508.ondevice.s1.explain

import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonFailKind
import org.nova508.ondevice.s1.json.JsonReadFailure
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.json.StrictJsonReader

/**
 * L 의 JSON 읽기와 값 비교(b23d8dc `statement_validation.parse` :38 · `exact` :86 · `identifier` :78 · `keys` :61,
 * 06302aa `parse_json` :49). 두 parse 는 수 표현만 다르다(core 는 int 로, 06302aa 는 lexeme token 으로). [JNum] 은
 * lexeme 을 들고 있으므로 하나로 둔다 — int 비교는 값으로, 실수 비교는 lexeme 으로 한다(Python 타입 규칙과 같음).
 * 실패는 모두 stage `parse`.
 *
 * 두 입구:
 *  - [read]: 언어모델 계약 v0.2 읽기 profile `nova508.s1.json-reader.v1`(5a4f1ae `s1_phone_contract_v02.read_json`) — 봉투 · 사건 ·
 *    요청 · 레코드 · stub 목록. 한도 위반은 `INVALID_JSON`/parse, 외톨이 서로게이트 escape 는 값에 남는다.
 *  - [parse]: 채택 코어(b23d8dc) 안의 parse. 언어모델 코어에는 읽기 한도가 없다(계약 v0.2 머리말: S2 항목) — 앱은 한도 · 외톨이
 *    서로게이트를 앱 진단([org.nova508.ondevice.s1.S1CFailure])으로 둔다(정본 결과 미고정 · 보류).
 */
object LJson {
    fun parse(raw: ByteArray): JsonValue = mapped { StrictJsonReader.read(raw, StrictJsonReader.Profile.GUARDED) }

    fun read(raw: ByteArray): JsonValue = mapped { StrictJsonReader.read(raw, StrictJsonReader.Profile.L_READER_V1) }

    private inline fun mapped(action: () -> JsonValue): JsonValue = try {
        action()
    } catch (e: JsonReadFailure) {
        when (e.kind) {
            JsonFailKind.DUPLICATE -> fail(LCode.DUPLICATE_JSON_KEY, e.detail, "parse")
            JsonFailKind.NONFINITE -> fail(LCode.NONFINITE_NUMBER, e.detail, "parse")
            JsonFailKind.UTF8, JsonFailKind.SYNTAX, JsonFailKind.TRAILING, JsonFailKind.LIMIT ->
                fail(LCode.INVALID_JSON, "${e.kind}: ${e.detail}", "parse")
            // D_LOADER_V2만 생성하는 종류다. L 입구의 profile이 잘못 연결되면 언어모델 판정으로 바꾸지 않는다.
            JsonFailKind.SCALAR -> throw e
        }
    }

    fun isInt(v: JsonValue?) = v is JNum && v.isInt
    fun isFloat(v: JsonValue?) = v is JNum && !v.isInt

    /** Python `type(a) is type(b)` 뒤 `==`. int 는 값(-0 == 0), FloatToken 은 lexeme. */
    fun exact(a: JsonValue?, b: JsonValue?): Boolean = when {
        a is JNum && b is JNum -> if (a.isInt != b.isInt) false else if (a.isInt) a.bigInteger() == b.bigInteger() else a.lexeme == b.lexeme
        a is JObj && b is JObj -> a.keys == b.keys && a.keys.all { exact(a[it], b[it]) }
        a is JArr && b is JArr -> a.items.size == b.items.size && a.items.indices.all { exact(a.items[it], b.items[it]) }
        a is JStr && b is JStr -> a.value == b.value
        a is JBool && b is JBool -> a.value == b.value
        a is JNull && b is JNull -> true
        else -> false
    }

    private val CANONICAL_UUID = Regex("[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

    /** `str(uuid.UUID(value)) == value` 와 같다: 소문자 하이픈 정규형만, 판은 보지 않는다. */
    fun isCanonicalUuid(v: JsonValue?) = v is JStr && CANONICAL_UUID.matches(v.value)

    fun identifier(v: JsonValue?, stage: String = StrictFailure.DEFAULT_STAGE) {
        if (!isCanonicalUuid(v)) fail(LCode.UNKNOWN_ID, "canonical UUID required", stage)
    }

    private val NUMERIC_KEYS = setOf("score", "bbox_xywh", "category_id", "class_index", "detection_index")

    /** L `keys(obj, fields)`: 추가 키가 누락보다 먼저, 추가 안에서는 hold → 수치 키 → 그 밖. */
    fun keys(obj: JsonValue?, fields: Set<String>, stage: String = StrictFailure.DEFAULT_STAGE): JObj {
        if (obj !is JObj) fail(LCode.TYPE_MISMATCH, "object required", stage)
        val extra = obj.keys - fields
        if (extra.isNotEmpty()) {
            val code = when {
                "hold" in extra -> LCode.HOLD_RELEASE
                extra.any { it in NUMERIC_KEYS } -> LCode.NUMERIC_REWRITE
                else -> LCode.UNKNOWN_FIELD
            }
            fail(code, extra.sorted().toString(), stage)
        }
        if (obj.keys != fields) fail(LCode.TYPE_MISMATCH, "required field missing", stage)
        return obj
    }

    fun str(v: JsonValue?): String? = (v as? JStr)?.value
}

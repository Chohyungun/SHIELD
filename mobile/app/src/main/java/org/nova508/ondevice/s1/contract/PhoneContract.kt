package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.CanonicalWriter
import org.nova508.ondevice.s1.json.DecimalLexeme
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JsonValue
import java.math.BigInteger

/**
 * 언어모델 06302aa `llm/s1_phone_contract.py`(채택 전)의 공용 규칙 이식: `integer` :81, `canonical_bytes` :97,
 * `_decimal` :240, `_closed`, `_uuid`, `_equal`. 수는 lexeme 그대로 두고 Double 을 거치지 않는다.
 */
object PhoneContract {
    val PIN_NAMES = listOf("bundle_pin", "class_map_pin", "generation_pin", "retrieval_pin", "fixture_pin")

    val MAX_INTEGER: BigInteger = BigInteger.TWO.pow(53) - BigInteger.ONE
    private val MAX_TEXT = MAX_INTEGER.toString()

    /** `integer(value, minimum, maximum, stage)`: 정수 token 이 아니거나 ±(2^53−1) 밖이면 TYPE_MISMATCH, 필드 범위 밖은 INPUT_INVALID. */
    fun integer(
        v: JsonValue?,
        minimum: BigInteger = -MAX_INTEGER,
        maximum: BigInteger = MAX_INTEGER,
        stage: String = "admission",
    ): BigInteger {
        if (v !is JNum || !v.isInt) fail(LCode.TYPE_MISMATCH, "exact bounded integer required", stage)
        val digits = v.lexeme.removePrefix("-")
        if (digits.length > MAX_TEXT.length || (digits.length == MAX_TEXT.length && digits > MAX_TEXT)) {
            fail(LCode.TYPE_MISMATCH, "integer outside interoperable range", stage)
        }
        val n = v.bigInteger()
        if (n < minimum || n > maximum) fail(LCode.INPUT_INVALID, "integer outside field range", stage)
        return n
    }

    fun integer(v: JsonValue?, minimum: Long, maximum: Long, stage: String) =
        integer(v, BigInteger.valueOf(minimum), BigInteger.valueOf(maximum), stage)

    /**
     * `canonical_bytes`: 정수 token 은 범위 확인 뒤 lexeme 그대로, 실수 token 은 lexeme 그대로, 키는 code point 순.
     * 정수 범위(`TYPE_MISMATCH`/canonical)를 먼저 보고, 엄격 UTF-8 인코딩 실패(외톨이 서로게이트)는 `INVALID_JSON`/canonical
     * (Python 은 문자열을 다 만든 뒤 `.encode("utf-8")` 에서 실패한다, L 설계 §2.3).
     */
    fun canonicalBytes(v: JsonValue): ByteArray {
        checkIntegers(v)
        return try {
            CanonicalWriter.bytes(v, CanonicalWriter.Numbers.LEXEME)
        } catch (e: org.nova508.ondevice.s1.S1CFailure) {
            if (e.code != org.nova508.ondevice.s1.S1C.JSON_LONE_SURROGATE) throw e
            fail(LCode.INVALID_JSON, "UTF-8 encode: lone surrogate", "canonical")
        }
    }

    private fun checkIntegers(v: JsonValue) {
        when (v) {
            is JNum -> if (v.isInt) integer(v, stage = "canonical")
            is JArr -> v.items.forEach { checkIntegers(it) }
            is JObj -> v.members.sortedWith { a, b -> org.nova508.ondevice.s1.json.PyText.compareCodePoints(a.first, b.first) }
                .forEach { checkIntegers(it.second) }
            else -> Unit
        }
    }

    /** `_decimal`: 정수는 `integer()` 범위 뒤, 실수는 lexeme 그대로 정확한 십진. 그 밖 타입은 TYPE_MISMATCH. */
    fun decimal(v: JsonValue?, stage: String): DecimalLexeme {
        if (v is JNum && v.isInt) return DecimalLexeme.of(integer(v, stage = stage).toString())
        if (v !is JNum) fail(LCode.TYPE_MISMATCH, "numeric token required", stage)
        return DecimalLexeme.of(v.lexeme)
    }

    fun closed(v: JsonValue?, keys: Set<String>, stage: String): JObj {
        if (v !is JObj || v.keys != keys) fail(LCode.TYPE_MISMATCH, "closed object keys required", stage)
        return v
    }

    fun uuid(v: JsonValue?, stage: String) = LJson.identifier(v, stage)

    /** `_equal`: 정수 token 은 `integer()` 를 통과한 값으로(실패하면 다름), 타입이 다르면 다름. */
    fun equal(a: JsonValue?, b: JsonValue?): Boolean {
        if (a is JNum && b is JNum && a.isInt && b.isInt) {
            val x = try { integer(a, stage = "admission") } catch (_: StrictFailure) { return false }
            val y = try { integer(b, stage = "admission") } catch (_: StrictFailure) { return false }
            return x == y
        }
        if (a is JObj && b is JObj) return a.keys == b.keys && a.keys.all { equal(a[it], b[it]) }
        if (a is JArr && b is JArr) return a.items.size == b.items.size && a.items.indices.all { equal(a.items[it], b.items[it]) }
        return LJson.exact(a, b)
    }
}

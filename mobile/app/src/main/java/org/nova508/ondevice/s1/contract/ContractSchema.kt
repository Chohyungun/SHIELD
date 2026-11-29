package org.nova508.ondevice.s1.contract

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.S1C
import org.nova508.ondevice.s1.S1CFailure
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNull
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.json.PyText
import org.nova508.ondevice.s1.json.StrictJsonReader
import java.math.BigInteger

/**
 * L `_schema` / `validate_schema`(06302aa s1_phone_contract.py :151~:237, 5a4f1ae 에서 바뀌지 않음)의 이식.
 * 일반 JSON Schema 엔진이 아니라 L schema 4개(v0.2 봉투 · 레코드 · 자료 목록, stub 목록 v0.1)가 쓰는 키워드 부분집합만 그 순서대로 본다:
 * anyOf → const → enum → type(+정수 범위) → minLength · pattern → required · additionalProperties · properties
 * → minItems · items → allOf → if/then/else. 실패는 모두 TYPE_MISMATCH(stage 는 호출자).
 * 정규식은 Python `re.fullmatch` 의미로 옮긴다: `\d` 는 Python Nd 표([PyText])로 바꾸고, 그 밖의 문자 부류
 * escape(`\w` `\s` `\b` 등)가 나오면 지원하지 않는 schema 로 보고 C 진단으로 멈춘다.
 */
class ContractSchema private constructor(val name: String, val root: JObj) {
    private val patterns = HashMap<String, Regex>()

    fun validate(value: JsonValue, stage: String = "admission") = check(value, root, stage, "$")

    private fun reject(path: String, stage: String): Nothing = fail(LCode.TYPE_MISMATCH, "schema mismatch at $path", stage)

    private fun check(value: JsonValue, rule: JObj, stage: String, path: String) {
        (rule["anyOf"] as? JArr)?.let { options ->
            val ok = options.items.any { child ->
                try {
                    check(value, child as JObj, stage, path)
                    true
                } catch (_: StrictFailure) {
                    false
                }
            }
            if (!ok) reject(path, stage)
        }
        if (rule.has("const") && !PhoneContract.equal(value, rule["const"])) reject(path, stage)
        (rule["enum"] as? JArr)?.let { e -> if (e.items.none { PhoneContract.equal(value, it) }) reject(path, stage) }
        val kind = rule["type"]?.let { (it as? JStr)?.value ?: unsupported("type must be a string") }
        if (kind != null) {
            val ok = when (kind) {
                "null" -> value is JNull
                "boolean" -> value is JBool
                "string" -> value is JStr
                "object" -> value is JObj
                "array" -> value is JArr
                "integer" -> value is JNum && value.isInt
                else -> unsupported("type $kind")
            }
            if (!ok) reject(path, stage)
        }
        if (kind == "integer") {
            val n = PhoneContract.integer(value, stage = stage)
            val lo = rule["minimum"]?.let { bound(it) } ?: -PhoneContract.MAX_INTEGER
            val hi = rule["maximum"]?.let { bound(it) } ?: PhoneContract.MAX_INTEGER
            if (n < lo || n > hi) reject(path, stage)
        }
        if (value is JStr) {
            val minLength = rule["minLength"]?.let { bound(it) } ?: BigInteger.ZERO
            if (BigInteger.valueOf(PyText.codePointLength(value.value).toLong()) < minLength) reject(path, stage)
            (rule["pattern"] as? JStr)?.let { if (!regex(it.value).matches(value.value)) reject(path, stage) }
        }
        if (value is JObj) {
            val props = rule["properties"] as? JObj ?: JObj(emptyList())
            val required = (rule["required"] as? JArr)?.items?.map { (it as JStr).value } ?: emptyList()
            if (!value.keys.containsAll(required)) reject(path, stage)
            val extra = value.keys - props.keys
            val additional = rule["additionalProperties"]
            if (extra.isNotEmpty() && additional is JBool && !additional.value) reject(path, stage)
            for (key in value.keys.sortedWith(PyText.CODE_POINT_ORDER)) {
                val child = props[key] ?: additional ?: JObj(emptyList())
                if (child is JObj) check(value[key]!!, child, stage, "$path.$key")
            }
        }
        if (value is JArr) {
            val minItems = rule["minItems"]?.let { bound(it) } ?: BigInteger.ZERO
            if (BigInteger.valueOf(value.items.size.toLong()) < minItems) reject(path, stage)
            val items = rule["items"] as? JObj ?: JObj(emptyList())
            value.items.forEachIndexed { i, item -> check(item, items, stage, "$path[$i]") }
        }
        (rule["allOf"] as? JArr)?.items?.forEach { check(value, it as JObj, stage, path) }
        if (rule.has("if")) {
            val branch = try {
                check(value, rule["if"] as JObj, stage, path)
                "then"
            } catch (_: StrictFailure) {
                "else"
            }
            (rule[branch] as? JObj)?.let { check(value, it, stage, path) }
        }
    }

    private fun bound(v: JsonValue): BigInteger =
        (v as? JNum)?.takeIf { it.isInt }?.bigInteger() ?: unsupported("non-integer bound")

    private fun regex(pattern: String): Regex = patterns.getOrPut(pattern) { Regex(translate(pattern)) }

    private fun unsupported(what: String): Nothing = throw S1CFailure(S1C.UNSUPPORTED_VALUE, "schema $name: $what")

    /** Python `re` 패턴 → java.util.regex. `\d` 만 바꾸고, 다른 문자 부류 escape 는 거부한다. */
    private fun translate(p: String): String {
        val out = StringBuilder()
        var i = 0
        while (i < p.length) {
            val c = p[i]
            if (c == '\\' && i + 1 < p.length) {
                val n = p[i + 1]
                when {
                    n == 'd' -> out.append(PyText.digitClass())
                    n.isLetterOrDigit() -> unsupported("regex escape \\$n")
                    else -> out.append(c).append(n)
                }
                i += 2
            } else {
                out.append(c)
                i++
            }
        }
        return out.toString()
    }

    companion object {
        /** 언어모델 5a4f1ae 계약 v0.2 schema 사본의 sha256(검증 규칙 단계 B, 독립 검토 전). 읽기 전에 먼저 대조한다. */
        val PINNED = mapOf(
            "phone_call" to "cfcf44cb9071a1f0281d3009c70075f5b3958142be5e9f07941573d9bed6dba0",
            "analysis_local_record" to "97a674835224cb752bdbc278855beb27f7dc70d7e502cb5868bc744976aa4b48",
            // 언어모델 a5b1146 `contracts/s1_r2/analysis_local_record.v0.3.schema.json`(레코드 v0.3 — v0.2 와 상수 둘만 다르다).
            "analysis_local_record_v03" to "2067f779aa8af1e20bf293cc010eaac2a9ff55e7ef46bbb50692035b6a6695f6",
            "golden_manifest" to "3b211d84dba40a12cb24f7592e765e5a3f762ea7128a4c7c042ace457f3c4f50",
            "stub_set" to "518a58da7bdd9f93c99e5dc32f875f2a016654505a87f9a851b2ec1a868fbf9f",
        )

        fun load(name: String, raw: ByteArray): ContractSchema {
            val want = PINNED[name] ?: throw S1CFailure(S1C.COPY_INTEGRITY, "unknown contract schema $name")
            if (Hex.sha256(raw) != want) throw S1CFailure(S1C.COPY_INTEGRITY, "schema $name sha256 differs from pin")
            return ContractSchema(name, StrictJsonReader.read(raw) as JObj)
        }
    }
}

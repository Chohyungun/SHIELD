package org.nova508.ondevice.s1.json

import org.nova508.ondevice.s1.S1C
import org.nova508.ondevice.s1.S1CFailure
import java.math.BigInteger
import java.nio.CharBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets

/**
 * Python `json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()` 와
 * 같은 바이트(미니스펙 §2-2 13 · 14행). 키는 code point 순(UTF-16 단위 비교 금지), 문자열 escape 는
 * `"` `\\` `\b` `\f` `\n` `\r` `\t` 만 짧게, 나머지 U+0000~001F 는 소문자 `\u00xx`, 그 밖(DEL · U+2028 · 한글 · `/`)은 그대로.
 * UTF-8 인코딩은 엄격하다 — 외톨이 서로게이트를 `?` 로 바꾸지 않고 앱 진단으로 실패한다.
 *
 * 수 표기 방식:
 *  - [Numbers.LEXEME]: 원시 lexeme 그대로(L `l-snapshot-token-preserving-v0.1`, 언어모델 06302aa `canonical_bytes` :97).
 *  - [Numbers.PY_INT]: 정수는 Python `str(int)`(예: `-0` → `0`), 실수는 정본 경로에 없으므로 앱 진단
 *    (지식 모듈 adea206 `canonical` :35, 언어모델 b23d8dc `encoded` :29 — 둘 다 Python 객체를 직렬화한다).
 * 정수 범위 검사는 호출 층 몫이다(D `K_SCHEMA` · L `TYPE_MISMATCH`).
 */
object CanonicalWriter {
    enum class Numbers { LEXEME, PY_INT }

    fun text(v: JsonValue, numbers: Numbers): String = StringBuilder().also { write(it, v, numbers) }.toString()

    fun bytes(v: JsonValue, numbers: Numbers): ByteArray = encodeUtf8(text(v, numbers))

    fun encodeUtf8(s: String): ByteArray = try {
        val buf = StandardCharsets.UTF_8.newEncoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .encode(CharBuffer.wrap(s))
        ByteArray(buf.remaining()).also { buf.get(it) }
    } catch (e: CharacterCodingException) {
        throw S1CFailure(S1C.JSON_LONE_SURROGATE, "UTF-8 encode: $e")
    }

    private fun write(out: StringBuilder, v: JsonValue, numbers: Numbers) {
        when (v) {
            is JNull -> out.append("null")
            is JBool -> out.append(if (v.value) "true" else "false")
            is JStr -> writeString(out, v.value)
            is JNum -> when (numbers) {
                Numbers.LEXEME -> out.append(v.lexeme)
                Numbers.PY_INT -> {
                    if (!v.isInt) throw S1CFailure(S1C.UNSUPPORTED_VALUE, "non-integer number in value-normalised JSON: ${v.lexeme}")
                    out.append(BigInteger(v.lexeme).toString())
                }
            }
            is JArr -> {
                out.append('[')
                v.items.forEachIndexed { i, item ->
                    if (i > 0) out.append(',')
                    write(out, item, numbers)
                }
                out.append(']')
            }
            is JObj -> {
                out.append('{')
                v.members.sortedWith { a, b -> PyText.compareCodePoints(a.first, b.first) }.forEachIndexed { i, (k, item) ->
                    if (i > 0) out.append(',')
                    writeString(out, k)
                    out.append(':')
                    write(out, item, numbers)
                }
                out.append('}')
            }
        }
    }

    fun writeString(out: StringBuilder, s: String) {
        out.append('"')
        for (c in s) {
            when (c) {
                '"' -> out.append("\\\"")
                '\\' -> out.append("\\\\")
                '\n' -> out.append("\\n")
                '\r' -> out.append("\\r")
                '\t' -> out.append("\\t")
                '\b' -> out.append("\\b")
                '\u000c' -> out.append("\\f")
                else -> if (c.code < 0x20) out.append("\\u00").append(HEX[c.code ushr 4]).append(HEX[c.code and 0xf]) else out.append(c)
            }
        }
        out.append('"')
    }

    private const val HEX = "0123456789abcdef"
}

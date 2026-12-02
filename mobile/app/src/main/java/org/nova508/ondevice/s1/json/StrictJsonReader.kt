package org.nova508.ondevice.s1.json

import org.nova508.ondevice.s1.S1C
import org.nova508.ondevice.s1.S1CFailure
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets

/** 읽기 실패의 종류. 코드 이름(L `INVALID_JSON` 등 · D `K_JSON`)은 호출 층이 붙인다(미니스펙 §2-1). */
enum class JsonFailKind { UTF8, SYNTAX, TRAILING, DUPLICATE, NONFINITE, LIMIT, SCALAR }

class JsonReadFailure(val kind: JsonFailKind, val detail: String, val offset: Int) :
    RuntimeException("$kind at $offset: $detail")

/**
 * 엄격 JSON 읽기(미니스펙 §2). 판정 순서는 CPython `json.loads(raw.decode("utf-8"), object_pairs_hook=…,
 * parse_constant=…)` 와 같게 둔다 — 언어모델 b23d8dc `statement_validation.parse`(:38) · 언어모델 06302aa `parse_json`(:49) ·
 * 지식 모듈 adea206 `strict_json`(:56) 의 공통 동작:
 *  1. 입력 전체를 엄격 UTF-8 로 먼저 해독한다(잘못된 바이트는 다른 어떤 오류보다 먼저).
 *  2. 왼쪽부터 읽는다. 문법 오류 · `NaN`/`Infinity`/`-Infinity` 는 그 token 위치에서 실패한다.
 *  3. 중복 키는 **객체가 닫힐 때** member 순서의 첫 중복으로 판정한다(안쪽 객체가 먼저 닫힌다).
 *  4. 뿌리 값 뒤에는 공백(SP · TAB · LF · CR)만 올 수 있다.
 * 수는 lexeme 그대로 [JNum] 에 담고 범위는 보지 않는다(소비하는 층이 본다).
 *
 * 명시적 profile([Profile]):
 *  - [Profile.GUARDED](지식 로더 네임스페이스 · 채택된 언어모델 코어 b23d8dc 의 raw parse): 정본이 결과를 고정하지 않은 경계를 [S1CFailure] 로
 *    거부한다(게이트 수정 3) — 읽기 한도([checkLimits]), 외톨이 서로게이트 escape.
 *  - [Profile.L_READER_V1](언어모델 계약 v0.2 가 소유한 입력 — 봉투 · 사건 · 요청 · 레코드 · stub 목록): 한도 위반은
 *    [JsonFailKind.LIMIT](호출 층이 `INVALID_JSON`/parse 로), 외톨이 서로게이트 escape 는 Python `json.loads` 처럼 값에 그대로
 *    담는다 — 정규 직렬화의 엄격 인코딩에서 실패한다(설명 설계 §2.3, `INVALID_JSON`/canonical).
 *  - [Profile.D_LOADER_V2]: 같은 한도와 파싱을 끝낸 뒤 키·값 스칼라를 검사한다. 지식 호출 층이 K_JSON으로 연결한다.
 * 재귀를 쓰지 않으므로 스택은 넘치지 않는다.
 */
object StrictJsonReader {
    /**
     * 읽기 한도(검증 규칙): L 읽기 profile `nova508.s1.json-reader.v1`(500dc20 `구현 규약`
     * §2.2, 검증 규칙 승인)과 같은 값 · 같은 세는 법 · 같은 우선순위. [Profile.GUARDED] 에서는 앱 진단(`S1C_*`) · 보류
     * (지식 로더 네임스페이스, 검증 규칙 §3 D2), [Profile.L_READER_V1] 에서는 계약 코드 `INVALID_JSON`/parse(검증 규칙). 실제 S1 산출물의 최대값은 깊이 10 · 수 토큰 24자 · 지수 3자리다(L 미니스펙 §2.2).
     * 정수 자릿수 가드(CPython 4300자리)는 수 토큰 가드에 포함된다(64자 < 4300).
     */
    const val MAX_DEPTH = 64
    const val MAX_NUMBER_TOKEN = 64
    const val MAX_EXPONENT_DIGITS = 4

    fun decodeUtf8(raw: ByteArray): String = try {
        StandardCharsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .decode(ByteBuffer.wrap(raw)).toString()
    } catch (e: CharacterCodingException) {
        throw JsonReadFailure(JsonFailKind.UTF8, e.toString(), 0)
    }

    enum class Profile { GUARDED, L_READER_V1, D_LOADER_V2 }

    /** UTF-8 해독 > 한도 사전 검사 > 파싱(문법 · 뒤 텍스트 · 비유한 수는 그 토큰에서, 중복 키는 객체가 닫힐 때). */
    fun read(raw: ByteArray, profile: Profile = Profile.GUARDED): JsonValue {
        val text = decodeUtf8(raw)
        when (profile) {
            Profile.GUARDED -> checkLimits(text)
            Profile.L_READER_V1 -> limitViolation(text)?.let { throw JsonReadFailure(JsonFailKind.LIMIT, it.second, 0) }
            Profile.D_LOADER_V2 -> limitViolation(text)?.let { throw JsonReadFailure(JsonFailKind.LIMIT, it.second, 0) }
        }
        val value = Parser(text, keepLoneSurrogates = profile == Profile.L_READER_V1 || profile == Profile.D_LOADER_V2).parseDocument()
        if (profile == Profile.D_LOADER_V2) {
            UnicodeScalars.violation(value)?.let { throw JsonReadFailure(JsonFailKind.SCALAR, it, 0) }
        }
        return value
    }

    /**
     * 한도 사전 검사(L §2.2 의 2단계). 해독된 글자열 전체를 보되 문자열 안은 세지 않는다. 위반은 입력의 어디에 있든
     * 문법 오류 · 비유한 수 · 중복 키 · 외톨이 서로게이트보다 먼저다.
     * - 깊이: `[` `{` 에서 +1, `]` `}` 에서 −1(0 아래로 내려가지 않음). 65 에 닿으면 위반(64겹 수용).
     * - 수 토큰: `-` 또는 `0-9` 로 시작해 `0-9 + - . e E` 가 이어지는 최대 연속열. 길이 65 이상이면 위반. 첫 `e`/`E`
     *   뒤(부호 하나는 건너뜀)의 연속 숫자가 5개 이상이면 위반(앞자리 0 도 센다).
     * - 문자열: 문자열 밖의 `"` 에서 시작해 escape 되지 않은 `"` 에서 끝난다. `\` 다음 글자는 건너뛴다. 닫히지 않은
     *   문자열은 입력 끝까지로 보고 검사를 끝낸다(오류는 파서가 낸다).
     */
    fun checkLimits(s: String) {
        limitViolation(s)?.let { (code, detail) -> throw S1CFailure(code, detail) }
    }

    /** 첫 한도 위반(앱 진단 코드, 설명) 또는 null. 세는 법은 [checkLimits] 설명 그대로. */
    fun limitViolation(s: String): Pair<String, String>? {
        var depth = 0
        var i = 0
        val n = s.length
        while (i < n) {
            val c = s[i]
            when {
                c == '"' -> {
                    i++
                    while (i < n && s[i] != '"') i += if (s[i] == '\\') 2 else 1
                    if (i >= n) return null
                    i++
                }
                c == '[' || c == '{' -> {
                    depth++
                    if (depth > MAX_DEPTH) return S1C.JSON_DEPTH to "nesting > $MAX_DEPTH at $i"
                    i++
                }
                c == ']' || c == '}' -> {
                    if (depth > 0) depth--
                    i++
                }
                c == '-' || c in '0'..'9' -> {
                    val start = i
                    while (i < n && (s[i] in '0'..'9' || s[i] == '+' || s[i] == '-' || s[i] == '.' || s[i] == 'e' || s[i] == 'E')) i++
                    if (i - start > MAX_NUMBER_TOKEN) return S1C.JSON_NUMBER_TOKEN to "number token of ${i - start} chars at $start"
                    var j = start
                    while (j < i && s[j] != 'e' && s[j] != 'E') j++
                    if (j < i) {
                        j++
                        if (j < i && (s[j] == '+' || s[j] == '-')) j++
                        var digits = 0
                        while (j < i && s[j] in '0'..'9') {
                            digits++
                            j++
                        }
                        if (digits > MAX_EXPONENT_DIGITS) return S1C.NUMBER_EXPONENT to "exponent with $digits digits at $start"
                    }
                }
                else -> i++
            }
        }
        return null
    }

    private class Frame(val isObject: Boolean) {
        val members = ArrayList<Pair<String, JsonValue>>()
        val items = ArrayList<JsonValue>()
        var key: String? = null
    }

    private class Parser(val s: String, val keepLoneSurrogates: Boolean) {
        var pos = 0

        fun fail(kind: JsonFailKind, detail: String): Nothing = throw JsonReadFailure(kind, detail, pos)

        fun skipWs() {
            while (pos < s.length) {
                val c = s[pos]
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') pos++ else return
            }
        }

        fun parseDocument(): JsonValue {
            skipWs()
            val stack = ArrayDeque<Frame>()
            var produced: JsonValue = parseValueOrOpen(stack)
            while (true) {
                if (stack.isEmpty()) {
                    skipWs()
                    if (pos != s.length) fail(JsonFailKind.TRAILING, "Extra data")
                    return produced
                }
                val top = stack.last()
                if (top.isObject) top.members.add(top.key!! to produced) else top.items.add(produced)
                skipWs()
                if (pos >= s.length) fail(JsonFailKind.SYNTAX, "unterminated container")
                val c = s[pos]
                produced = when {
                    c == ',' -> {
                        pos++
                        skipWs()
                        if (top.isObject) readKey(top)
                        parseValueOrOpen(stack)
                    }
                    top.isObject && c == '}' -> {
                        pos++
                        stack.removeLast()
                        closeObject(top)
                    }
                    !top.isObject && c == ']' -> {
                        pos++
                        stack.removeLast()
                        JArr(top.items)
                    }
                    else -> fail(JsonFailKind.SYNTAX, "Expecting ',' delimiter")
                }
            }
        }

        /** 객체 닫힘: member 순서의 첫 중복 키(Python object_pairs_hook 과 같은 위치 · 같은 키). */
        fun closeObject(f: Frame): JsonValue {
            val seen = HashSet<String>()
            for ((k, _) in f.members) if (!seen.add(k)) fail(JsonFailKind.DUPLICATE, k)
            return JObj(f.members)
        }

        fun readKey(f: Frame) {
            if (pos >= s.length || s[pos] != '"') fail(JsonFailKind.SYNTAX, "Expecting property name enclosed in double quotes")
            f.key = parseString()
            skipWs()
            if (pos >= s.length || s[pos] != ':') fail(JsonFailKind.SYNTAX, "Expecting ':' delimiter")
            pos++
            skipWs()
        }

        /**
         * 값 하나를 읽어 돌려준다. 컨테이너가 열리면 스택에 넣고, 비어 있으면 바로 닫아 값으로 돌려주며,
         * 비어 있지 않으면 첫 값을 계속 읽는다(반복, 재귀 없음).
         */
        fun parseValueOrOpen(stack: ArrayDeque<Frame>): JsonValue {
            while (true) {
                if (pos >= s.length) fail(JsonFailKind.SYNTAX, "Expecting value")
                when (val c = s[pos]) {
                    '{', '[' -> {
                        pos++ // 깊이는 [checkLimits] 가 먼저 막았다
                        val f = Frame(c == '{')
                        skipWs()
                        if (f.isObject) {
                            if (pos < s.length && s[pos] == '}') {
                                pos++
                                return JObj(emptyList())
                            }
                            stack.addLast(f)
                            readKey(f)
                        } else {
                            if (pos < s.length && s[pos] == ']') {
                                pos++
                                return JArr(emptyList())
                            }
                            stack.addLast(f)
                        }
                    }
                    '"' -> return JStr(parseString())
                    'N' -> {
                        if (s.startsWith("NaN", pos)) fail(JsonFailKind.NONFINITE, "NaN")
                        fail(JsonFailKind.SYNTAX, "Expecting value")
                    }
                    'I' -> {
                        if (s.startsWith("Infinity", pos)) fail(JsonFailKind.NONFINITE, "Infinity")
                        fail(JsonFailKind.SYNTAX, "Expecting value")
                    }
                    't' -> return literal("true", JBool(true))
                    'f' -> return literal("false", JBool(false))
                    'n' -> return literal("null", JNull)
                    '-' -> {
                        if (s.startsWith("-Infinity", pos)) fail(JsonFailKind.NONFINITE, "-Infinity")
                        return parseNumber()
                    }
                    else -> if (c in '0'..'9') return parseNumber() else fail(JsonFailKind.SYNTAX, "Expecting value")
                }
            }
        }

        fun literal(word: String, v: JsonValue): JsonValue {
            if (!s.startsWith(word, pos)) fail(JsonFailKind.SYNTAX, "Expecting value")
            pos += word.length
            return v
        }

        fun isDigit(i: Int) = i < s.length && s[i] in '0'..'9'

        /** CPython `_match_number_unicode`: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)? — ASCII 숫자만. */
        fun parseNumber(): JsonValue {
            val start = pos
            if (s[pos] == '-') pos++
            if (pos < s.length && s[pos] == '0') {
                pos++
            } else if (pos < s.length && s[pos] in '1'..'9') {
                while (isDigit(pos)) pos++
            } else {
                fail(JsonFailKind.SYNTAX, "Expecting value")
            }
            var isInt = true
            if (pos < s.length && s[pos] == '.' && isDigit(pos + 1)) {
                pos++
                while (isDigit(pos)) pos++
                isInt = false
            }
            if (pos < s.length && (s[pos] == 'e' || s[pos] == 'E')) {
                val sign = pos + 1 < s.length && (s[pos + 1] == '+' || s[pos + 1] == '-')
                val digitAt = if (sign) pos + 2 else pos + 1
                if (isDigit(digitAt)) {
                    pos = digitAt
                    while (isDigit(pos)) pos++
                    isInt = false
                }
            }
            return JNum(s.substring(start, pos), isInt) // 길이 · 지수는 [checkLimits] 가 먼저 막았다
        }

        fun hex4(at: Int): Int {
            if (at + 4 > s.length) fail(JsonFailKind.SYNTAX, "Invalid \\uXXXX escape")
            var v = 0
            for (i in at until at + 4) {
                val d = Character.digit(s[i], 16)
                if (d < 0 || s[i].code > 0x7f) fail(JsonFailKind.SYNTAX, "Invalid \\uXXXX escape")
                v = v * 16 + d
            }
            return v
        }

        /** CPython scanstring(strict=True): 제어문자 거부, 서로게이트 쌍 escape 결합. 외톨이는 앱 진단. */
        fun parseString(): String {
            pos++ // 여는 따옴표
            val out = StringBuilder()
            while (true) {
                if (pos >= s.length) fail(JsonFailKind.SYNTAX, "Unterminated string")
                val c = s[pos]
                when {
                    c == '"' -> {
                        pos++
                        return out.toString()
                    }
                    c == '\\' -> {
                        if (pos + 1 >= s.length) fail(JsonFailKind.SYNTAX, "Unterminated string")
                        when (s[pos + 1]) {
                            '"' -> out.append('"')
                            '\\' -> out.append('\\')
                            '/' -> out.append('/')
                            'b' -> out.append('\b')
                            'f' -> out.append('\u000c')
                            'n' -> out.append('\n')
                            'r' -> out.append('\r')
                            't' -> out.append('\t')
                            'u' -> {
                                val u = hex4(pos + 2)
                                pos += 6
                                if (u in 0xD800..0xDBFF) {
                                    if (pos + 1 < s.length && s[pos] == '\\' && s[pos + 1] == 'u') {
                                        val lo = hex4(pos + 2)
                                        if (lo in 0xDC00..0xDFFF) {
                                            pos += 6
                                            out.append(u.toChar()).append(lo.toChar())
                                            continue
                                        }
                                    }
                                    if (!keepLoneSurrogates) throw S1CFailure(S1C.JSON_LONE_SURROGATE, "unpaired high surrogate escape before $pos")
                                } else if (u in 0xDC00..0xDFFF && !keepLoneSurrogates) {
                                    throw S1CFailure(S1C.JSON_LONE_SURROGATE, "unpaired low surrogate escape before $pos")
                                }
                                out.append(u.toChar())
                                continue
                            }
                            else -> fail(JsonFailKind.SYNTAX, "Invalid \\escape")
                        }
                        pos += 2
                    }
                    c.code < 0x20 -> fail(JsonFailKind.SYNTAX, "Invalid control character")
                    else -> {
                        out.append(c)
                        pos++
                    }
                }
            }
        }
    }
}

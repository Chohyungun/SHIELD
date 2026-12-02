package org.nova508.ondevice.s1.json

/**
 * 정본(CPython 3.11.17, Unicode 14.0.0 · pydantic 2.14.1)과 같은 글자 판정(미니스펙 §2-4).
 * JDK 17 `Character`(Unicode 13.0)나 ART(API 수준마다 다름)에 맡기지 않고 고정 표를 둔다.
 * 표는 한 벌이다(검증 규칙): 언어모델 5a4f1ae 가 낸 `unicode14_nd.json`(`nova508.s1.unicode-nd.v1`) ·
 * `python311_isspace.json`(`nova508.s1.python-isspace.v1`)의 구간 목록을 같은 순서로 옮겼고, 시험이 sha 를 대조한 L 사본과
 * 구간 · 개수가 같음을 확인한다(S1CharTableTest). [WHITE_SPACE] 는 따로 적지 않고 [PY_SPACE] 에서 U+001C~001F 를 빼서 만든다.
 */
object PyText {
    /** Python `str.isspace()` 구간(L `python311_isspace.json` ranges, 10구간 29자). 각 구간은 [start, end]. */
    private val PY_SPACE_RANGES: IntArray = intArrayOf(
        0x9, 0xD, 0x1C, 0x20, 0x85, 0x85, 0xA0, 0xA0, 0x1680, 0x1680, 0x2000, 0x200A, 0x2028, 0x2029, 0x202F, 0x202F,
        0x205F, 0x205F, 0x3000, 0x3000,
    )

    /** pydantic `\s`(rust-regex Unicode White_Space)가 Python 공백과 다른 글자: U+001C~001F(정보 구분자 넷). */
    private val INFORMATION_SEPARATORS: Set<Int> = (0x1C..0x1F).toSet()

    /**
     * 공백 표 둘(검증 규칙 §3 D4, 검증 규칙). 둘 다 고정 표이고 JDK `Character` 판정에 기대지 않는다.
     * - [PY_SPACE]: Python `str.isspace()`(29개) — 질의 context 의 `strip()` 판정(D `knowledge_v1.py:68-72`), 채택된 언어모델 코어의 context 값 검사.
     * - [WHITE_SPACE]: Unicode White_Space(25개) — 묶음 `Text` 의 `\S`(pydantic 기본 엔진 rust-regex, D `knowledge_v1_schema.py:7`).
     * 차이는 U+001C~001F 넷(질의에서는 공백, 묶음 `Text` 에서는 글자). 지식 로더 2판 `QUERY-context-*` · `SCHEMA-text-*` 가 대조한다.
     */
    val PY_SPACE: Set<Int> = expand(PY_SPACE_RANGES)

    val WHITE_SPACE: Set<Int> = PY_SPACE - INFORMATION_SEPARATORS

    private fun expand(ranges: IntArray): Set<Int> = (0 until ranges.size step 2).flatMap { ranges[it]..ranges[it + 1] }.toSet()

    /** 시험용: 구간 목록 사본([start, end] 쌍). */
    fun pySpaceRanges(): List<List<Int>> = pairs(PY_SPACE_RANGES)
    fun ndRanges(): List<List<Int>> = pairs(ND_RANGES)
    private fun pairs(r: IntArray) = (0 until r.size step 2).map { listOf(r[it], r[it + 1]) }

    /** Python `re` 의 `\d`(Unicode Nd, L `unicode14_nd.json` ranges, 62구간 660자). 각 구간은 [start, end]. */
    private val ND_RANGES: IntArray = intArrayOf(
        0x30, 0x39, 0x660, 0x669, 0x6F0, 0x6F9, 0x7C0, 0x7C9, 0x966, 0x96F, 0x9E6, 0x9EF, 0xA66, 0xA6F,
        0xAE6, 0xAEF, 0xB66, 0xB6F, 0xBE6, 0xBEF, 0xC66, 0xC6F, 0xCE6, 0xCEF, 0xD66, 0xD6F, 0xDE6, 0xDEF,
        0xE50, 0xE59, 0xED0, 0xED9, 0xF20, 0xF29, 0x1040, 0x1049, 0x1090, 0x1099, 0x17E0, 0x17E9,
        0x1810, 0x1819, 0x1946, 0x194F, 0x19D0, 0x19D9, 0x1A80, 0x1A89, 0x1A90, 0x1A99, 0x1B50, 0x1B59,
        0x1BB0, 0x1BB9, 0x1C40, 0x1C49, 0x1C50, 0x1C59, 0xA620, 0xA629, 0xA8D0, 0xA8D9, 0xA900, 0xA909,
        0xA9D0, 0xA9D9, 0xA9F0, 0xA9F9, 0xAA50, 0xAA59, 0xABF0, 0xABF9, 0xFF10, 0xFF19, 0x104A0, 0x104A9,
        0x10D30, 0x10D39, 0x11066, 0x1106F, 0x110F0, 0x110F9, 0x11136, 0x1113F, 0x111D0, 0x111D9,
        0x112F0, 0x112F9, 0x11450, 0x11459, 0x114D0, 0x114D9, 0x11650, 0x11659, 0x116C0, 0x116C9,
        0x11730, 0x11739, 0x118E0, 0x118E9, 0x11950, 0x11959, 0x11C50, 0x11C59, 0x11D50, 0x11D59,
        0x11DA0, 0x11DA9, 0x16A60, 0x16A69, 0x16AC0, 0x16AC9, 0x16B50, 0x16B59, 0x1D7CE, 0x1D7FF,
        0x1E140, 0x1E149, 0x1E2F0, 0x1E2F9, 0x1E950, 0x1E959, 0x1FBF0, 0x1FBF9,
    )

    val ND_RANGE_COUNT get() = ND_RANGES.size / 2
    val ND_CHAR_COUNT get() = (0 until ND_RANGES.size step 2).sumOf { ND_RANGES[it + 1] - ND_RANGES[it] + 1 }

    fun isPySpace(cp: Int) = cp in PY_SPACE
    fun isWhiteSpace(cp: Int) = cp in WHITE_SPACE

    fun isPyDigit(cp: Int): Boolean {
        var i = 0
        while (i < ND_RANGES.size) {
            if (cp < ND_RANGES[i]) return false
            if (cp <= ND_RANGES[i + 1]) return true
            i += 2
        }
        return false
    }

    fun codePoints(s: String): IntArray = s.codePoints().toArray()

    fun codePointLength(s: String) = s.codePointCount(0, s.length)

    /** Python `s.strip()` 뒤 비었는가. */
    fun isPyBlank(s: String) = codePoints(s).all { isPySpace(it) }

    /** pydantic `pattern=r"\S"`(부분 검색) — White_Space 가 아닌 글자가 하나라도 있는가. */
    fun hasNonWhiteSpace(s: String) = codePoints(s).any { !isWhiteSpace(it) }

    /** Python `re.search(r"\d", s)`. */
    fun containsPyDigit(s: String) = codePoints(s).any { isPyDigit(it) }

    /** Python str 비교(code point 사전순). */
    fun compareCodePoints(a: String, b: String): Int {
        var i = 0
        var j = 0
        while (i < a.length && j < b.length) {
            val ca = a.codePointAt(i)
            val cb = b.codePointAt(j)
            if (ca != cb) return ca.compareTo(cb)
            i += Character.charCount(ca)
            j += Character.charCount(cb)
        }
        return if (i < a.length) 1 else if (j < b.length) -1 else 0
    }

    /**
     * Python `int()` 이 Nd 한 글자에 주는 값(0~9), Nd 가 아니면 -1. 각 구간은 0 으로 시작하는 10자 묶음(0x1D7CE~0x1D7FF 는
     * 다섯 묶음)이라 `(cp - 시작) % 10` 이다. Java `Character.digit` 은 Unicode 판이 달라(Java 17 = 13, CPython 3.11 = 14) 쓰지 않는다.
     */
    fun digitValue(cp: Int): Int {
        var i = 0
        while (i < ND_RANGES.size) {
            if (cp < ND_RANGES[i]) return -1
            if (cp <= ND_RANGES[i + 1]) return (cp - ND_RANGES[i]) % 10
            i += 2
        }
        return -1
    }

    val CODE_POINT_ORDER: Comparator<String> = Comparator { a, b -> compareCodePoints(a, b) }

    /** java.util.regex 문자 부류로 쓴 Python `\d`(Unicode 14 Nd). */
    fun digitClass(): String = buildString {
        append('[')
        var i = 0
        while (i < ND_RANGES.size) {
            append("\\x{").append(Integer.toHexString(ND_RANGES[i])).append("}-\\x{").append(Integer.toHexString(ND_RANGES[i + 1])).append('}')
            i += 2
        }
        append(']')
    }
}

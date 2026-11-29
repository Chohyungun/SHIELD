package org.nova508.ondevice.s1.knowledge

import org.nova508.ondevice.s1.S1C
import org.nova508.ondevice.s1.S1CFailure

/**
 * D `checked_time`(:132) — Python 3.11 `datetime.fromisoformat(value)` + 시간대 필수 → 실패는 `K_SCHEMA`.
 * Python 3.11 은 구분자 아무 글자, 시만 있는 시각, `YYYYMMDD`, 주차 날짜, 쉼표 소수 등 넓게 받는다. C 는 그 전부를
 * 옮기지 않고 RFC 3339 부분집합만 판정한다(미니스펙 §3-3, 질문 D9, 검증 규칙 §3 · 검증 규칙):
 *   `YYYY-MM-DDTHH:MM:SS[.소수][Z|±HH:MM]` (ASCII 숫자, 소수 자릿수 제한 없음 — Python 도 6자리 뒤는 버리고 받는다)
 * 부분집합 안에서는 Python 과 같은 범위 규칙(연 ≥ 1, 달력 일, 시 0~23, 분 · 초 0~59, 시간대 |offset| < 24h)으로
 * 판정한다. 시간대가 없는 시각(D 가 거부)은 지금처럼 `K_SCHEMA` 다. 부분집합 밖의 문자열과 시간대 분 ≥ 60(Python 은
 * 받는다) 은 C 진단 `S1C_TIME_FORMAT` 으로 거부한다 — 정본이 받는 꼴(D 2판 `TIME-*` 8건)은 대조에서 "의도된 차이",
 * 정본도 거부하는 꼴은 "보류" 로 센다(통과로 세지 않는다). 앱 묶음의 시각은 모두 `2026-11-16T00:00:00+00:00` 형식이다.
 */
object PyIsoTime {
    private val SUBSET = Regex(
        "([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\\.([0-9]+))?(Z|[+-]([0-9]{2}):([0-9]{2}))?",
    )

    fun checked(value: String) {
        val m = SUBSET.matchEntire(value) ?: throw S1CFailure(S1C.TIME_FORMAT, "outside the ported fromisoformat subset")
        val g = m.groupValues
        val year = g[1].toInt()
        val month = g[2].toInt()
        val day = g[3].toInt()
        if (year < 1 || month !in 1..12 || day !in 1..daysIn(year, month)) bad()
        if (g[4].toInt() > 23 || g[5].toInt() > 59 || g[6].toInt() > 59) bad()
        val tz = g[8]
        if (tz.isEmpty()) bad() // 시간대 없는 시각: Python 은 읽지만 D 가 거부한다
        if (tz != "Z") {
            val hh = g[9].toInt()
            val mm = g[10].toInt()
            if (mm > 59) throw S1CFailure(S1C.TIME_FORMAT, "offset minutes >= 60 (accepted by Python, not ported)")
            if (hh * 60 + mm >= 24 * 60) bad()
        }
    }

    private fun bad(): Nothing = kfail("K_SCHEMA", "review timestamp must be ISO 8601 with timezone")

    private fun daysIn(year: Int, month: Int): Int = when (month) {
        2 -> if ((year % 4 == 0 && year % 100 != 0) || year % 400 == 0) 29 else 28
        4, 6, 9, 11 -> 30
        else -> 31
    }
}

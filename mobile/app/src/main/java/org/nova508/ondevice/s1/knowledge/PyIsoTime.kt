package org.nova508.ondevice.s1.knowledge

import org.nova508.ondevice.s1.S1C
import org.nova508.ondevice.s1.S1CFailure

/**
 * Python 3.11 `datetime.fromisoformat`에서 아래 형식만 옮겼다.
 *
 * `YYYY-MM-DDTHH:MM:SS[.소수][Z|±HH:MM]`
 *
 * ASCII 숫자를 쓴다. 소수 자릿수에 상한은 없다. Python도 6자리 뒤는 버리고 읽는다.
 * 날짜와 시각은 Python과 같은 범위(연 ≥ 1, 달력 일, 시 0~23, 분과 초 0~59, |offset| < 24h)를 적용한다.
 * 시간대가 없으면 `K_SCHEMA`다. 다른 형식이나 시간대의 분이 60 이상인 값은 `S1C_TIME_FORMAT`으로 거부한다.
 * Python 기준이 받는 값은 대조 시험에서 의도된 차이로, 기준도 거부하는 값은 보류로 센다.
 * 앱 묶음에는 `2026-11-16T00:00:00+00:00` 형식을 쓴다.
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
        if (tz.isEmpty()) bad()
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

package org.nova508.ondevice.s1.knowledge

/** 검토 시각의 명시적 부분집합. 원문·소수 초·offset을 다시 쓰지 않는다. */
object ReviewTimeV2 {
    private val PATTERN = Regex(
        "([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\\.[0-9]+)?(Z|[+-]([0-9]{2}):([0-9]{2}))",
    )

    fun checked(value: String) {
        val m = PATTERN.matchEntire(value) ?: kfail("K_SCHEMA", "review timestamp grammar")
        val g = m.groupValues
        val year = g[1].toInt()
        val month = g[2].toInt()
        val day = g[3].toInt()
        val leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
        val days = intArrayOf(31, if (leap) 29 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
        val maxDay = if (month in 1..12) days[month - 1] else 0
        if (year !in 1..9999 || day !in 1..maxDay) kfail("K_SCHEMA", "review timestamp calendar")
        if (g[4].toInt() > 23 || g[5].toInt() > 59 || g[6].toInt() > 59) kfail("K_SCHEMA", "review timestamp clock range")
        if (g[7] != "Z" && (g[8].toInt() > 23 || g[9].toInt() > 59)) kfail("K_SCHEMA", "review timestamp offset range")
    }
}

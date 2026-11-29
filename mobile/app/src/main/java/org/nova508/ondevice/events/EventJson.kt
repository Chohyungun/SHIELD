package org.nova508.ondevice.events

/**
 * 키 순서를 호출자가 고정하는 JSON 객체. 맵 순회 순서에 기대지 않으려고 키 · 값 목록을 그대로 들고 있다.
 * 같은 키를 두 번 넣으면 거부한다.
 */
class JsonObj private constructor(val keys: List<String>, val values: List<Any?>) {
    class Builder {
        private val keys = ArrayList<String>()
        private val values = ArrayList<Any?>()

        fun put(key: String, value: Any?): Builder {
            require(key !in keys) { "duplicate key $key" }
            keys += key
            values += value
            return this
        }

        fun build(): JsonObj = JsonObj(keys.toList(), values.toList())
    }

    companion object {
        fun of(vararg pairs: Pair<String, Any?>): JsonObj =
            pairs.fold(Builder()) { b, (k, v) -> b.put(k, v) }.build()
    }
}

/**
 * 결정적 JSON 작성기(검증 규칙-A). 표준 라이브러리만 쓴다 — JVM 시험과 기기(ART)가 같은 코드로 바이트를 만든다.
 *
 * - 문자열: `"` · `\` · U+0000~U+001F 만 이스케이프(`\"` · `\\` · `\u00xx`), 나머지는 그대로(UTF-8 로 인코딩).
 *   짝 없는 서로게이트는 거부한다.
 * - 수: Int · Long 은 십진, Double 은 `java.lang.Double.toString` 만. NaN · ±Infinity 거부. Float 등 다른 수 타입은
 *   거부한다(호출자가 Double 로 넓히는 시점을 스스로 정하게 한다).
 * - 객체는 [JsonObj](키 순서 고정), 배열은 List. 공백 없음.
 * 남는 차이: JDK 17 과 ART 의 `Double.toString` 이 같은 값에 다른 자릿수를 낼 수 있다. 둘 다 같은 binary64 로
 * 돌아오므로 서버 정규값은 같다(미확인 목록).
 */
object EventJson {
    fun write(value: Any?): String = StringBuilder().also { append(it, value) }.toString()

    fun utf8(value: Any?): ByteArray = write(value).toByteArray(Charsets.UTF_8)

    private fun append(sb: StringBuilder, v: Any?) {
        when (v) {
            null -> sb.append("null")
            is Boolean -> sb.append(if (v) "true" else "false")
            is Int -> sb.append(v.toString())
            is Long -> sb.append(v.toString())
            is Double -> {
                require(!v.isNaN() && !v.isInfinite()) { "non-finite number $v" }
                sb.append(java.lang.Double.toString(v))
            }
            is String -> appendString(sb, v)
            is JsonObj -> {
                sb.append('{')
                for (i in v.keys.indices) {
                    if (i > 0) sb.append(',')
                    appendString(sb, v.keys[i])
                    sb.append(':')
                    append(sb, v.values[i])
                }
                sb.append('}')
            }
            is List<*> -> {
                sb.append('[')
                for (i in v.indices) {
                    if (i > 0) sb.append(',')
                    append(sb, v[i])
                }
                sb.append(']')
            }
            else -> throw IllegalArgumentException("unsupported JSON value type ${v.javaClass.name}")
        }
    }

    private fun appendString(sb: StringBuilder, s: String) {
        sb.append('"')
        var i = 0
        while (i < s.length) {
            val c = s[i]
            when {
                c == '"' -> sb.append("\\\"")
                c == '\\' -> sb.append("\\\\")
                c.code < 0x20 -> sb.append("\\u").append(Integer.toHexString(c.code).padStart(4, '0'))
                Character.isHighSurrogate(c) -> {
                    require(i + 1 < s.length && Character.isLowSurrogate(s[i + 1])) { "unpaired high surrogate at $i" }
                    sb.append(c).append(s[i + 1])
                    i++
                }
                Character.isLowSurrogate(c) -> throw IllegalArgumentException("unpaired low surrogate at $i")
                else -> sb.append(c)
            }
            i++
        }
        sb.append('"')
    }
}

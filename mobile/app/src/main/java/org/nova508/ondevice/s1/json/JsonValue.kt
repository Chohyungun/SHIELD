package org.nova508.ondevice.s1.json

import java.math.BigInteger

/**
 * 무손실 JSON 트리(미니스펙 §2-1). 수는 원문 lexeme 로만 들고 Double 을 거치지 않는다(R10).
 * 객체는 입력 순서의 member 목록이며 중복 키는 [StrictJsonReader] 가 닫힘 시점에 거부한 뒤에만 만들어진다.
 */
sealed class JsonValue

data class JStr(val value: String) : JsonValue()

/** [lexeme] 은 JSON number 문법 그대로. `.` · `e` · `E` 가 없으면 [isInt]. */
data class JNum(val lexeme: String, val isInt: Boolean) : JsonValue() {
    fun bigInteger(): BigInteger {
        check(isInt) { "정수 lexeme 아님: $lexeme" }
        return BigInteger(lexeme)
    }
}

data class JBool(val value: Boolean) : JsonValue()

object JNull : JsonValue() {
    override fun toString() = "null"
}

data class JArr(val items: List<JsonValue>) : JsonValue()

class JObj(members: List<Pair<String, JsonValue>>) : JsonValue() {
    val members: List<Pair<String, JsonValue>> = members.toList()
    private val index: LinkedHashMap<String, JsonValue> = LinkedHashMap()

    init {
        for ((k, v) in this.members) require(index.put(k, v) == null) { "중복 키는 읽기기에서 거부된다: $k" }
    }

    val keys: Set<String> get() = index.keys
    val size: Int get() = members.size
    operator fun get(key: String): JsonValue? = index[key]
    fun has(key: String) = index.containsKey(key)

    override fun equals(other: Any?) = other is JObj && other.members == members
    override fun hashCode() = members.hashCode()
    override fun toString() = members.joinToString(prefix = "{", postfix = "}") { "${it.first}=${it.second}" }
}

/** 트리를 코드에서 만들 때 쓰는 짧은 생성기. 정수는 십진 정규 lexeme 로 둔다. */
object J {
    fun obj(vararg pairs: Pair<String, JsonValue>) = JObj(pairs.toList())
    fun obj(pairs: List<Pair<String, JsonValue>>) = JObj(pairs)
    fun arr(items: List<JsonValue>) = JArr(items)
    fun str(s: String) = JStr(s)
    fun int(v: Long) = JNum(v.toString(), true)
    fun int(v: BigInteger) = JNum(v.toString(), true)
    fun bool(v: Boolean) = JBool(v)
    fun strOrNull(s: String?): JsonValue = if (s == null) JNull else JStr(s)
}

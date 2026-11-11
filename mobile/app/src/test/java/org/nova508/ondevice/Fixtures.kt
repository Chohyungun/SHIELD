package org.nova508.ondevice

import org.json.JSONArray
import org.json.JSONObject

/** src/test/resources 의 공용 fixture(Python 이 생성) 를 읽는다. */
object Fixtures {
    fun load(name: String): JSONObject {
        val stream = javaClass.classLoader!!.getResourceAsStream(name) ?: error("missing fixture $name")
        return JSONObject(stream.bufferedReader(Charsets.UTF_8).readText())
    }

    private fun keysOf(o: JSONObject): Set<String> = o.keys().asSequence().toSet()

    /** 키 순서와 정수/실수 표기 차이를 무시하고 JSON 값을 비교한다. */
    fun same(a: Any?, b: Any?): Boolean = when {
        a is JSONObject && b is JSONObject ->
            keysOf(a) == keysOf(b) && keysOf(a).all { k -> same(a.get(k), b.get(k)) }
        a is JSONArray && b is JSONArray ->
            a.length() == b.length() && (0 until a.length()).all { same(a.get(it), b.get(it)) }
        a is Number && b is Number -> a.toDouble() == b.toDouble()
        else -> a == b
    }
}

package org.nova508.ondevice.s1.json

import java.util.ArrayDeque

/** UTF-16의 정상 high-low는 한 스칼라다. 입력을 정규화하거나 대체하지 않는다. */
object UnicodeScalars {
    fun hasLoneSurrogate(value: String): Boolean {
        var i = 0
        while (i < value.length) {
            val c = value[i++]
            if (c.isHighSurrogate()) {
                if (i == value.length || !value[i].isLowSurrogate()) return true
                i++
            } else if (c.isLowSurrogate()) return true
        }
        return false
    }

    /** 스칼라 뿌리 0, 컨테이너 1. 키 검사 뒤 자식을 넣는 LIFO 순회. */
    fun violation(value: JsonValue, maxDepth: Int? = null): String? {
        val pending = ArrayDeque<Pair<JsonValue, Int>>()
        pending.addLast(value to 0)
        while (pending.isNotEmpty()) {
            val (node, parentDepth) = pending.removeLast()
            if (node is JStr && hasLoneSurrogate(node.value)) return "lone surrogate in string"
            if (node is JObj || node is JArr) {
                val depth = parentDepth + 1
                if (maxDepth != null && depth > maxDepth) return "canonical nesting depth"
                if (node is JObj) {
                    for ((key, _) in node.members) {
                        if (hasLoneSurrogate(key)) return "lone surrogate in string"
                    }
                    node.members.forEach { pending.addLast(it.second to depth) }
                } else {
                    (node as JArr).items.forEach { pending.addLast(it to depth) }
                }
            }
        }
        return null
    }

    /** 거부 자체가 UTF-8로 기록되도록 외톨이만 ASCII escape한다. */
    fun safeDetail(value: String): String {
        val out = StringBuilder()
        var i = 0
        while (i < value.length) {
            val c = value[i++]
            if (c.isHighSurrogate() && i < value.length && value[i].isLowSurrogate()) {
                out.append(c).append(value[i++])
            } else if (c.isSurrogate()) {
                out.append("\\u").append(c.code.toString(16).padStart(4, '0'))
            } else out.append(c)
        }
        return out.toString()
    }
}

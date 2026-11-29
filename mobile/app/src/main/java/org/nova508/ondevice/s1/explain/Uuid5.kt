package org.nova508.ondevice.s1.explain

import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.UUID

/**
 * Python `uuid.uuid5(namespace, name)`(RFC 4122 판 5): SHA-1(namespace 16바이트 + name 의 UTF-8)의 앞 16바이트에
 * 판 5 · RFC 변형 비트를 넣는다. `UUID.nameUUIDFromBytes`(MD5, 판 3)는 쓰지 않는다(미니스펙 §8-1).
 */
object Uuid5 {
    fun of(namespace: UUID, name: String): UUID {
        val sha1 = MessageDigest.getInstance("SHA-1")
        val ns = ByteArray(16)
        for (i in 0 until 8) ns[i] = (namespace.mostSignificantBits ushr (56 - 8 * i)).toByte()
        for (i in 0 until 8) ns[8 + i] = (namespace.leastSignificantBits ushr (56 - 8 * i)).toByte()
        sha1.update(ns)
        sha1.update(name.toByteArray(StandardCharsets.UTF_8))
        val h = sha1.digest().copyOf(16)
        h[6] = ((h[6].toInt() and 0x0f) or 0x50).toByte()
        h[8] = ((h[8].toInt() and 0x3f) or 0x80).toByte()
        var msb = 0L
        var lsb = 0L
        for (i in 0 until 8) msb = (msb shl 8) or (h[i].toLong() and 0xff)
        for (i in 8 until 16) lsb = (lsb shl 8) or (h[i].toLong() and 0xff)
        return UUID(msb, lsb)
    }

    /** `str(uuid.uuid5(uuid.UUID(requestId), str(index)))` — statement_id. */
    fun statementId(requestId: String, index: Int): String = of(UUID.fromString(requestId), index.toString()).toString()
}

package org.nova508.ondevice.s1.explain

import org.nova508.ondevice.s1.S1Versions
import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.JsonValue

/** 언어모델 b23d8dc `statement_adapter.load_policy`(:17) 이식. 원본 바이트와 그 sha256 을 돌려준다. */
object Policy {
    const val MODE = "synthetic_stub"

    class Loaded(raw: ByteArray, val sha256: String) {
        private val bytes = raw.copyOf()
        val raw: ByteArray get() = bytes.copyOf()
    }

    fun load(raw: ByteArray): Loaded {
        val policy = LJson.parse(raw) as JObj
        if ((policy["schema"] as? JStr)?.value != S1Versions.POLICY || (policy["mode"] as? JStr)?.value != MODE) {
            fail(LCode.UNSUPPORTED_VERSION, "S1 fixed policy required")
        }
        val catalog = (policy["catalog"] as JArr).items.map { it as JObj }
        val keys = HashSet<JsonValue?>()
        val pairs = HashSet<Pair<JsonValue?, JsonValue?>>()
        catalog.forEach { keys.add(it["key"]); pairs.add(it["section"] to it["text"]) }
        if (keys.size != catalog.size || pairs.size != catalog.size) fail(LCode.SUPPORT_UNVERIFIED, "duplicate statement catalog")
        return Loaded(raw, Hex.sha256(raw))
    }
}

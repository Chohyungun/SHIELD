package org.nova508.ondevice.s1.app

import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import java.util.UUID

/** 화면 재시도도 저장 본문만 입력으로 받는다. 기존 시도는 고치지 않는다. */
object AnalysisRequests {
    fun isReplay(body: ByteArray): Boolean {
        val e = LJson.read(body) as JObj
        return e["data_origin"] == JStr("synthetic") &&
            (e["model"] as? JObj)?.get("model_id") == JStr("s1-replay-detector")
    }

    fun fresh(eventId: String, choice: ContextChoice, parent: String?, readBody: (String) -> ByteArray?,
        newId: () -> String = { UUID.randomUUID().toString() }): AnalysisInput {
        val body = requireNotNull(readBody(eventId)) { "stored event body missing" }
        require(isReplay(body)) { "S1 analysis requires a synthetic replay event" }
        val id = newId()
        require(id != parent) { "retry requires a new request_id" }
        return AnalysisInput(eventId, body, choice, id, parent)
    }
}

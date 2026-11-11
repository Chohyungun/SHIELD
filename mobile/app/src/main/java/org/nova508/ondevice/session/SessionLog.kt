package org.nova508.ondevice.session

import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File

/**
 * 세션 디렉터리(앱 전용 외부 저장소 files/sessions/<session_id>/):
 * header.json · frames.jsonl · resources.jsonl · footer.json(+ frames/ 이벤트 프레임 JPEG).
 * 형식은 mobile/tools/log_schema.json 이 고정하고 Mac 요약기가 검증한다.
 */
class SessionLog(val dir: File) : AutoCloseable {
    private val frames: BufferedWriter
    private val resources: BufferedWriter

    init {
        dir.mkdirs()
        frames = File(dir, "frames.jsonl").bufferedWriter()
        resources = File(dir, "resources.jsonl").bufferedWriter()
    }

    fun header(o: JSONObject) = File(dir, "header.json").writeText(o.toString(1))

    @Synchronized fun frame(o: JSONObject) {
        frames.write(o.toString()); frames.newLine()
    }

    @Synchronized fun resource(o: JSONObject) {
        resources.write(o.toString()); resources.newLine()
    }

    fun footer(o: JSONObject) {
        synchronized(this) { frames.flush(); resources.flush() }
        File(dir, "footer.json").writeText(o.toString(1))
    }

    override fun close() {
        synchronized(this) { frames.close(); resources.close() }
    }
}

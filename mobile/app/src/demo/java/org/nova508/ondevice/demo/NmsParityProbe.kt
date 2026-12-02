package org.nova508.ondevice.demo

import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.BuildConfig
import java.io.FileDescriptor
import java.io.FileOutputStream

/** Shell-only check of the packaged Kotlin kernel on the host model's FP16 output. */
object NmsParityProbe {
    @JvmStatic fun main(args: Array<String>) {
        val profile = requireNotNull(packagedNmsProfile())
        val reader = System.`in`.bufferedReader()
        val header = JSONObject(requireNotNull(reader.readLine()))
        require(header.getInt("schema") == 1 && header.getInt("count") == 50)
        val output = FileOutputStream(FileDescriptor.out).bufferedWriter(Charsets.UTF_8)
        output.appendLine(JSONObject().put("version", BuildConfig.VERSION_NAME)
            .put("commit", BuildConfig.GIT_COMMIT).put("policy", profile.describe(300)).toString())
        repeat(50) {
            val row = JSONObject(requireNotNull(reader.readLine()))
            val channels = row.getJSONArray("raw")
            require(channels.length() == 6)
            val count = channels.getJSONArray(0).length()
            require(count in 0..8400 && row.getInt("size") == 640)
            val raw = FloatArray(count * channels.length())
            for (c in 0 until channels.length()) {
                val channel = channels.getJSONArray(c)
                require(channel.length() == count)
                for (i in 0 until count) raw[c * count + i] = channel.getDouble(i).toFloat()
            }
            val ds = profile.detections(raw, 2, count, 300,
                row.getInt("w"), row.getInt("h"), 640, 640, "normalized")
            val dets = JSONArray(ds.map { listOf(it.anchorIndex, it.classIndex, it.score, it.x, it.y, it.w, it.h) })
            output.appendLine(JSONObject().put("id", row.getInt("id")).put("dets", dets).toString())
        }
        require(reader.readLine() == null)
        output.flush()
    }
}

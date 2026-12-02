package org.nova508.ondevice.demo

import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File

/** 실행기가 기록하는 현재 세션의 완성된 프레임 줄만 읽는다. */
internal class DemoFrameLog(private val file: File) {
    data class Stats(
        val processed: Long = 0,
        val detectedAt25: Long = 0,
        val detectedAt50: Long = 0,
        val detectedAt70: Long = 0,
        val inferenceMs: Double? = null,
        val detectedAtCustom: Long = 0,
    ) {
        fun detectedFrames(threshold: DemoDisplayThreshold): Long = when (threshold) {
            DemoDisplayThreshold.TWENTY_FIVE -> detectedAt25
            DemoDisplayThreshold.FIFTY -> detectedAt50
            DemoDisplayThreshold.SEVENTY -> detectedAt70
            else -> detectedAtCustom
        }
    }

    private var offset = 0L
    private var stats = Stats()
    private val custom = DemoDisplayThreshold.DEFAULT.takeUnless { it.percent in listOf(25, 50, 70) }

    fun read(): Stats {
        if (!file.isFile) return stats
        file.inputStream().use { input ->
            input.channel.position(offset)
            val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
            val line = ByteArrayOutputStream()
            while (true) {
                val size = input.read(buffer)
                if (size < 0) break
                var start = 0
                for (i in 0 until size) {
                    if (buffer[i] != '\n'.code.toByte()) continue
                    line.write(buffer, start, i - start)
                    val record = JSONObject(line.toByteArray().toString(Charsets.UTF_8))
                    // Postprocess는 점수순으로 반환한다. 로그가 목록을 잘라도 첫 검출은 최고 점수다.
                    val highest = record.getJSONArray("dets").optJSONArray(0)?.getDouble(4) ?: 0.0
                    stats = Stats(
                        processed = stats.processed + 1,
                        detectedAt25 = stats.detectedAt25 + if (DemoDisplayThreshold.TWENTY_FIVE.includes(highest)) 1 else 0,
                        detectedAt50 = stats.detectedAt50 + if (DemoDisplayThreshold.FIFTY.includes(highest)) 1 else 0,
                        detectedAt70 = stats.detectedAt70 + if (DemoDisplayThreshold.SEVENTY.includes(highest)) 1 else 0,
                        detectedAtCustom = stats.detectedAtCustom + if (custom?.includes(highest) == true) 1 else 0,
                        inferenceMs = record.getJSONObject("ms").getDouble("model"),
                    )
                    offset += line.size() + 1L
                    line.reset()
                    start = i + 1
                }
                line.write(buffer, start, size - start)
            }
        }
        return stats
    }
}

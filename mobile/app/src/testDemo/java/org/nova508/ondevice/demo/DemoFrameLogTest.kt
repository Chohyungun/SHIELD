package org.nova508.ondevice.demo

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.model.ClassMaps
import java.io.File

class DemoFrameLogTest {
    @get:Rule val tmp = TemporaryFolder()

    @Test fun usesLatestModelTimeAndCountsEachCompleteFrameOnce() {
        val file = File(tmp.root, "frames.jsonl")
        val log = DemoFrameLog(file)
        assertEquals(DemoFrameLog.Stats(), log.read())
        file.writeText("""{"n_det":2,"dets":[[0,0,1,1,0.69,0],[0,0,1,1,0.45,0]],"ms":{"model":18.5,"e2e":40.0}}""" + "\n")
        val custom = if (DemoDisplayThreshold.DEFAULT.percent in listOf(25, 50, 70)) 0L else 1L
        val first = DemoFrameLog.Stats(1, 1, 1, 0, 18.5, custom)
        assertEquals(first, log.read())

        file.appendText("""{"n_det":60,"dets":[[0,0,1,1,0.70,0]],"ms":{"model":9.75},"extra":"${"a".repeat(9000)}"}""")
        assertEquals(first, log.read())
        file.appendText("\n")
        assertEquals(DemoFrameLog.Stats(2, 2, 2, 1, 9.75, 2 * custom), log.read())
        file.appendText("""{"n_det":0,"dets":[],"ms":{"model":10.25}}""" + "\n")
        val final = DemoFrameLog.Stats(3, 2, 2, 1, 10.25, 2 * custom)
        assertEquals(final, log.read())
        assertEquals(final, log.read())
        assertEquals(2L, final.detectedFrames(DemoDisplayThreshold.FIFTY))
        assertEquals(1L, final.detectedFrames(DemoDisplayThreshold.SEVENTY))
        assertEquals(DemoFrameLog.Stats(), DemoFrameLog(File(tmp.root, "new-session.jsonl")).read())
    }

    @Test fun profileDefaultCountsScoresBelowThePublishedFloor() {
        val file = tmp.newFile()
        val cut = DemoDisplayThreshold.DEFAULT
        val bound = cut.percent / 100f
        val samples = listOf(Math.nextDown(bound), bound, 0f)
        file.bufferedWriter().use { writer ->
            for (score in samples) {
                val dets = if (score == 0f) JSONArray() else JSONArray(listOf(listOf(0, 0, 1, 1, score.toDouble(), 0)))
                writer.appendLine(JSONObject().put("dets", dets).put("ms", JSONObject().put("model", 1)).toString())
            }
        }
        val stats = DemoFrameLog(file).read()
        assertEquals(3L, stats.processed)
        assertEquals(1L, stats.detectedFrames(cut))
    }

    @Test fun boxesClassCountsAndLoggedFramesUseTheSameThresholdForBothModels() {
        for (map in listOf(ClassMaps.E01_SCRATCH_NC1_V1, ClassMaps.E02_SCRATCH_FLAKING_NC2_V1)) {
            val types = DemoDetectionTypes(map)
            val scores = listOf(listOf(0.70, 0.50, 0.25, 0.249), listOf(0.50), listOf(0.25), emptyList())
            val frames = scores.map { frame ->
                frame.mapIndexed { i, score -> Detection(i, i % map.categoryIds.size, score, 0.0, 0.0, 1.0, 1.0) }
            }
            val file = tmp.newFile()
            file.bufferedWriter().use { writer ->
                for (frame in frames) {
                    val boxes = JSONArray(frame.map { listOf(it.x, it.y, it.w, it.h, it.score, it.classIndex) })
                    writer.write(JSONObject().put("dets", boxes).put("ms", JSONObject().put("model", 4)).toString())
                    writer.newLine()
                }
            }
            val stats = DemoFrameLog(file).read()
            assertEquals(4L, stats.processed)
            val cases = listOf(
                Triple(DemoDisplayThreshold.TWENTY_FIVE, 3, "긁힘 2개 · 도막떨어짐 1개"),
                Triple(DemoDisplayThreshold.FIFTY, 2, "긁힘 1개 · 도막떨어짐 1개"),
                Triple(DemoDisplayThreshold.SEVENTY, 1, "긁힘 1개 · 도막떨어짐 0개"),
            )
            for ((threshold, expected, breakdown) in cases) {
                val visible = frames.map(threshold::visible)
                assertEquals(expected, visible.first().size)
                val detected = visible.count { it.isNotEmpty() }
                assertEquals(expected, detected)
                assertEquals(detected.toLong(), stats.detectedFrames(threshold))
                assertEquals(if (map == ClassMaps.E02_SCRATCH_FLAKING_NC2_V1) breakdown else null,
                    types.summary(visible.first()))
            }
        }
    }
}

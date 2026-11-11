package org.nova508.ondevice

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.nova508.ondevice.session.SessionFramePoller
import org.nova508.ondevice.session.SessionLog
import org.nova508.ondevice.session.sessionStopReason
import java.io.File

class SessionFramePollerTest {
    @get:Rule val temporaryFolder = TemporaryFolder()

    private class Scenario(
        camera: Boolean = true,
        durationS: Double = 0.0,
        emitFrames: Boolean = false,
    ) {
        var nowMs = 0L
        var reads = 0
        var requested = false
        var resources = JSONObject()
        var afterRead: () -> Unit = {}
        val poller = SessionFramePoller(camera, { timeoutMs ->
            assertEquals(1000L, timeoutMs)
            reads++
            check(reads <= 10) { "unbounded frame polling" }
            nowMs += timeoutMs
            afterRead()
            if (emitFrames) reads else null
        }) {
            sessionStopReason(requested, resources, nowMs / 1000.0, durationS)
        }
    }

    private fun footer(poller: SessionFramePoller<Int>, processed: Int): JSONObject {
        val directory = temporaryFolder.newFolder()
        SessionLog(directory).use { log ->
            log.footer(JSONObject().put("end_reason", poller.endReason)
                .put("frames_processed", processed))
        }
        return JSONObject(File(directory, "footer.json").readText())
    }

    @Test fun durationStopsWithoutFirstFrame() {
        val scenario = Scenario(durationS = 2.5)
        assertNull(scenario.poller.next())
        assertEquals(3, scenario.reads)
        assertEquals(3000L, scenario.nowMs)
        val recorded = footer(scenario.poller, 0)
        assertEquals("completed", recorded.getString("end_reason"))
        assertEquals(0, recorded.getInt("frames_processed"))
        assertNull(scenario.poller.next())
        assertEquals(3, scenario.reads)
    }

    @Test fun resourcesStopDuringRepeatedCameraTimeouts() {
        val cases = listOf(
            JSONObject().put("battery_temp_c", 45.0) to "safety_stop",
            JSONObject().put("thermal_status", 3) to "safety_stop",
            JSONObject().put("battery_pct", 20) to "budget_stop",
        )
        for ((resources, expected) in cases) {
            val scenario = Scenario()
            scenario.afterRead = { if (scenario.reads == 2) scenario.resources = resources }
            assertNull(scenario.poller.next())
            assertEquals(2, scenario.reads)
            assertEquals(expected, footer(scenario.poller, 0).getString("end_reason"))
        }
    }

    @Test fun userStopBeforeAndDuringFrameWait() {
        val before = Scenario()
        before.requested = true
        assertNull(before.poller.next())
        assertEquals(0, before.reads)
        assertEquals("user_stop", before.poller.endReason)

        val during = Scenario()
        during.afterRead = { during.requested = true }
        assertNull(during.poller.next())
        assertEquals(1, during.reads)
        assertEquals("user_stop", footer(during.poller, 0).getString("end_reason"))
    }

    @Test fun frameArrivingWithStopConditionIsNotProcessed() {
        val scenario = Scenario(emitFrames = true)
        scenario.afterRead = { scenario.resources.put("battery_temp_c", 45.0) }
        assertNull(scenario.poller.next())
        assertEquals(1, scenario.reads)
        assertEquals("safety_stop", scenario.poller.endReason)
    }

    @Test fun checksResourcesAfterProcessingBeforeNextFrame() {
        val scenario = Scenario(emitFrames = true)
        assertEquals(1, scenario.poller.next())
        assertFalse(scenario.poller.checkStopped())
        scenario.resources.put("battery_pct", 20)
        assertTrue(scenario.poller.checkStopped())
        assertNull(scenario.poller.next())
        assertEquals(1, scenario.reads)
        assertEquals("budget_stop", footer(scenario.poller, 1).getString("end_reason"))
    }

    @Test fun durationAlsoStopsNormalFrameStream() {
        val scenario = Scenario(durationS = 2.5, emitFrames = true)
        assertEquals(1, scenario.poller.next())
        assertEquals(2, scenario.poller.next())
        assertNull(scenario.poller.next())
        val recorded = footer(scenario.poller, 2)
        assertEquals("completed", recorded.getString("end_reason"))
        assertEquals(2, recorded.getInt("frames_processed"))
    }

    @Test fun cameraTimeoutRetriesButFileEofFinishes() {
        var reads = 0
        val camera = SessionFramePoller(true, { _ ->
            reads++
            if (reads == 1) null else 42
        }, { null })
        assertEquals(42, camera.next())
        assertEquals(2, reads)
        assertNull(camera.endReason)

        val file = Scenario(camera = false)
        assertNull(file.poller.next())
        assertEquals(1, file.reads)
        assertEquals("completed", file.poller.endReason)
    }

    @Test fun unknownResourcesDoNotStopAndSafetyPrecedesDuration() {
        val unknown = JSONObject().put("battery_temp_c", JSONObject.NULL)
            .put("battery_pct", JSONObject.NULL).put("thermal_status", JSONObject.NULL)
        assertNull(sessionStopReason(false, unknown, 100.0, 0.0))
        assertNull(sessionStopReason(false, JSONObject().put("battery_temp_c", 44.9)
            .put("thermal_status", 2).put("battery_pct", 21), 1.0, 2.0))
        assertEquals("safety_stop", sessionStopReason(false,
            JSONObject().put("thermal_status", 3), 3.0, 2.0))
    }
}

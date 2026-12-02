package org.nova508.ondevice.demo.report

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.util.UUID

internal class Captures(val times: List<Long>, val sid: String = "20261130-100000-abcd1234", detectorSha: String = "a".repeat(64)) {
    val model = JSONObject().put("model_id", "test-only").put("artifact_sha256", detectorSha)
        .put("class_map_version", REPORT_CLASS_MAP)
    val header = JSONObject().put("session_id", sid).put("model", model).put("config", JSONObject().put("data_origin", "own_capture"))
        .put("input", JSONObject().put("capture_source", "phone_camera_handheld").put("kind", "camera"))
    val footer = JSONObject().put("session_id", sid).put("frames_processed", times.size).put("events_queued", times.size)
        .put("end_reason", "user_stop")
    val frames = times.mapIndexed { i, t ->
        val n = i.toLong()*2
        n to RecordedFrame(n, t, n*500_000_000L, 100, 50, "cam:$n")
    }.toMap().toMutableMap()
    val blobs = times.indices.map { "fixture bytes $it".toByteArray() }
    val events = times.indices.map { i ->
        val n = i*2
        JSONObject().put("event_id", UUID(0, i.toLong()+1).toString())
            .put("schema_version", "nova508.inspection_event.v0.2").put("data_origin", "own_capture")
            .put("model", model).put("hold", JSONObject().put("flag", false))
            .put("capture", JSONObject().put("captured_at", "2026-11-30T10:00:%02d+09:00".format(i))
                .put("media_ref", sid).put("frame_index", n).put("source_ref", "cam:$n").put("source", "phone_camera_handheld"))
            .put("image", JSONObject().put("sha256", blobs[i].sha256()).put("bytes", blobs[i].size)
                .put("width", 100).put("height", 50).put("content_type", "image/jpeg"))
            .put("detections", JSONArray().put(box(302, .75)))
    }
    fun build(inspect: (EvidenceImage) -> Photo = { Photo.PRESENT }): List<ReportBundle> {
        val b = InspectionBundles(header, footer, frames)
        events.reversed().forEach { b.add(it.getString("event_id"), it) }
        return b.finish(inspect)
    }
    companion object {
        fun box(cat: Int, score: Double, coords: List<Double> = listOf(-.5, 10.0, 8.5, 40.5)) =
            JSONObject().put("category_id", cat).put("class_index", cat-302)
                .put("score", score).put("bbox_xywh", JSONArray(coords))
    }
}

class InspectionBundleTest {
    @Test fun airborneCameraProducesV1BundleForExplanationAndUsb() {
        val fixture = Captures(listOf(0, 1_000_000))
        val source = "phone_camera_airborne"
        fixture.header.getJSONObject("input").put("capture_source", source)
        fixture.events.forEach { it.getJSONObject("capture").put("source", source) }
        val bundle = fixture.build().single()
        assertEquals(source, bundle.data.getString("capture_source"))
        assertEquals("nova508.inspection_bundle.v1", bundle.data.getString("schema_version"))
        assertEquals("camera_pts_us", bundle.data.getString("time_basis"))
        assertFalse(bundle.data.has("session_device_model"))
        assertFalse(bundle.data.has("replay_source"))
        assertTrue(ReportLanguage.observe(bundle).line.contains("한 화면 최대 1개"))
        assertTrue(ReportSubmission.ready(bundle, null, hasPack = false, includeIncomplete = false))
        val explained = JSONObject().put("status", "ok")
        assertTrue(ReportSubmission.ready(bundle, explained, hasPack = true, includeIncomplete = false))
    }

    @Test fun onlyExplicitCompleteDcimReplayBuildsLocalVideoBundles() {
        val c = replayCapture(photo = false)
        val input = c.header.getJSONObject("input")
        val bundle = c.build().single().data
        assertEquals("phone_dcim_replay", bundle.getString("capture_source"))
        assertEquals("video_pts_us", bundle.getString("time_basis"))
        assertEquals(2, bundle.getInt("detection_frames"))
        c.footer.put("frames_dropped_pacing", 1)
        assertThrows(IllegalArgumentException::class.java) { c.build() }
        c.footer.put("frames_dropped_pacing", 0).put("end_reason", "user_stop")
        assertThrows(IllegalArgumentException::class.java) { c.build() }
        for (kind in listOf("file_video", "validation_video", "own_rehearsal_video")) {
            input.put("kind", kind)
            assertNull(reportCapture(c.header))
        }
    }

    @Test fun splitsOnlyBetweenDetectionsAndAggregatesBothClasses() {
        val c = Captures(listOf(0, 2_999_999, 4_000_000, 5_999_999))
        c.events[2].put("detections", JSONArray()).getJSONObject("hold").put("flag", true)
        c.events[1].getJSONObject("hold").put("flag", true)
        c.events[1].getJSONArray("detections").put(Captures.box(302, .5)).put(Captures.box(303, .9))
        val (first, second) = c.build()
        assertEquals(2, first.data.getInt("detection_frames"))
        assertEquals(1, second.data.getInt("detection_frames"))
        assertEquals(3, first.data.getJSONObject("cumulative_detections_by_class").getInt("302"))
        assertEquals(2, first.data.getJSONObject("max_boxes_per_frame_by_class").getInt("302"))
        assertEquals(1, first.data.getJSONObject("quality").getInt("held_detection_frames"))
        assertEquals(.9, first.data.getJSONObject("max_score_by_class").getDouble("303"), 0.0)
        assertTrue(second.data.getJSONObject("max_score_by_class").isNull("303"))
        assertEquals(0, second.data.getJSONObject("max_boxes_per_frame_by_class").getInt("303"))
        val boxes = first.photos.last().getJSONArray("boxes").objects()
        assertEquals(listOf(302, 302, 303), boxes.map { it.getInt("class") })
        assertEquals(listOf(0.0, .2, .08, 1.0), boxes.first().getJSONArray("xyxy_norm").let { xy -> List(4) { xy.getDouble(it) } })
        assertEquals(first.fingerprint, c.build().first().fingerprint)
    }
    @Test fun pictureRankingSpacingTiesAndDistinctBytes() {
        val c = Captures(listOf(0, 999999, 1000000, 1500000, 2000000, 3000000, 4000000))
        c.events[4].put("image", c.events[2].getJSONObject("image"))
        assertEquals(listOf(0,4,10), c.build().single().photos.map { it.getInt("frame_index") })
        c.events[1].put("detections", JSONArray().put(Captures.box(302, .99)))
        assertEquals(listOf(2,8,10), c.build().single().photos.map { it.getInt("frame_index") })
    }
    @Test fun missingInvalidPhotosAndZeroRepresentatives() {
        val c = Captures(listOf(0,1000000,2000000,3000000))
        val b = c.build { if (it.sha == c.blobs[0].sha256()) Photo.MISSING else if (it.sha == c.blobs[1].sha256()) Photo.INVALID else Photo.PRESENT }.single()
        assertEquals(2, b.photos.size)
        assertEquals(1, b.data.getJSONObject("quality").getInt("invalid_photos"))
        val zero = c.build { Photo.MISSING }.single()
        assertTrue(zero.photos.isEmpty())
        assertEquals("missing_photos", zero.data.getJSONObject("quality").getString("photo_issue"))
        assertEquals(b.id, zero.id)
    }
    @Test fun sensorFallbackAndNoSessionCrossing() {
        val c = Captures(listOf(10, 0))
        assertEquals("elapsed_realtime_ns", c.build().single().data.getString("time_basis"))
        val other = Captures(c.times, "20261130-100001-abcd1234")
        assertNotEquals(c.build().single().id, other.build().single().id)
        c.frames[2] = c.frames.getValue(2).copy(elapsed = -1)
        assertThrows(IllegalArgumentException::class.java) { c.build() }
    }
    @Test fun rejectsWrongOriginModelLinkageCoordinatesAndFooter() {
        fun reject(edit: (Captures) -> Unit) {
            val c = Captures(listOf(0)); edit(c)
            assertThrows(IllegalArgumentException::class.java) { c.build() }
        }
        reject { it.header.getJSONObject("config").put("data_origin","aihub") }
        reject { it.header.getJSONObject("config").put("detector","replay") }
        reject { it.header.getJSONObject("input").put("kind","validation_video") }
        reject { it.footer.put("session_id","other") }
        reject { it.footer.put("events_queued",2) }
        reject { it.events.first().getJSONObject("capture").put("source","drone") }
        reject { it.events.first().getJSONObject("capture").put("source_ref","elsewhere") }
        reject { it.events.first().put("detections", JSONArray().put(Captures.box(302,.4,listOf(-.501,0.0,1.0,1.0)))) }
        reject { it.events.first().put("detections", JSONArray().put(Captures.box(302,.4,listOf(-.5,0.0,.5,1.0)))) }
    }
    @Test fun identicalEventRepetitionIsIdempotentConflictsFail() {
        val c = Captures(listOf(0)); val b = InspectionBundles(c.header,c.footer,c.frames)
        val e = c.events.first(); val id = e.getString("event_id")
        b.add(id,e); b.add(id,JSONObject(e.toString()))
        assertEquals(1,b.finish { Photo.PRESENT }.single().data.getInt("detection_frames"))
        e.put("detections", JSONArray())
        assertThrows(IllegalArgumentException::class.java) { b.add(id,e) }
    }
}

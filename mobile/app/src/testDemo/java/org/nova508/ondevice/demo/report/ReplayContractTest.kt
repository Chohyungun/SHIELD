package org.nova508.ondevice.demo.report

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

internal fun replayCapture(photo: Boolean): Captures {
    val times = if (photo) List(8) { it * 250_000L } else listOf(0L, 1_000_000L)
    val fixture = Captures(times)
    val original = "a".repeat(64)
    val provenance = JSONObject()
        .put("media", if (photo) "phone_dcim_jpeg" else "phone_dcim_mp4")
        .put("original_path", "/sdcard/DCIM/Camera/test." + if (photo) "jpg" else "mp4")
        .put("original_sha256", original)
        .put("original_bytes", 1024)
        .put("captured_at", if (photo) "2026:12:01 09:30:00" else JSONObject.NULL)
        .put("device_model", if (photo) "SM-S911N" else JSONObject.NULL)
        .put("replayed_sha256", if (photo) "b".repeat(64) else original)
        .put("transform", if (photo) "exif_rotate+fit_long1280_even+2s_4fps_h264" else "none")
    fixture.header.put("device", JSONObject().put("model", "SM-S911N"))
    fixture.header.getJSONObject("input").put("kind", "own_camera_video").put("capture_source", "file_replay")
        .put("source_media", provenance.getString("media")).put("replay_source", provenance)
    fixture.header.getJSONObject("config").put("pacing", "max").put("save_event_frames", true)
    fixture.footer.put("end_reason", "completed").put("frames_dropped_pacing", 0)
    for ((index, event) in fixture.events.withIndex()) {
        val ref = "pts:${times[index]}"
        val frame = index * 2L
        fixture.frames[frame] = fixture.frames.getValue(frame).copy(ref = ref)
        event.getJSONObject("capture").put("source", "file_replay").put("source_ref", ref)
    }
    return fixture
}

class ReplayContractTest {
    private fun source(fixture: Captures) = fixture.header.getJSONObject("input").getJSONObject("replay_source")

    @Test fun acceptsMp4WithAbsentCameraTags() {
        val fixture = replayCapture(false)
        val b = fixture.build().single()
        assertTrue(ReportSubmission.validSource(b))
        assertTrue(b.data.getJSONObject("replay_source").isNull("captured_at"))
        assertTrue(b.data.getJSONObject("replay_source").isNull("device_model"))
        assertEquals("SM-S911N", b.data.getString("session_device_model"))
        assertEquals("nova508.inspection_bundle.v1.1", b.data.getString("schema_version"))
        assertEquals("video_pts_us", b.data.getString("time_basis"))
        source(fixture).put("device_model", "SM-S911N")
        assertTrue(ReportSubmission.validSource(fixture.build().single()))
    }

    @Test fun acceptsJpegWithOneBundleOnePhotoAndNoRepeatedCountsInExplanation() {
        val b = replayCapture(true).build().single()
        assertTrue(ReportSubmission.validSource(b))
        assertEquals(1, b.photos.size)
        assertEquals(b.data.getString("session_device_model"), b.data.getJSONObject("replay_source").getString("device_model"))
        assertEquals("nova508.inspection_bundle.v1.1", b.data.getString("schema_version"))
        val observation = ReportLanguage.observe(b)
        assertTrue(observation.line.startsWith("사진 1장 · "))
        assertFalse(observation.facts.getJSONObject("302").has("cumulative"))
        assertFalse(observation.rationale.contains("누적 관측"))
    }

    @Test fun rejectsSourceOutsideDcim() {
        val fixture = replayCapture(false)
        source(fixture).put("original_path", "/sdcard/Download/test.mp4")
        assertThrows(IllegalArgumentException::class.java) { fixture.build() }
    }

    @Test fun rejectsJpegDeviceMismatch() {
        val fixture = replayCapture(true)
        source(fixture).put("device_model", "SM-S906N")
        assertThrows(IllegalArgumentException::class.java) { fixture.build() }
        val video = replayCapture(false)
        source(video).put("device_model", "SM-S906N")
        assertThrows(IllegalArgumentException::class.java) { video.build() }
        video.header.remove("device")
        source(video).put("device_model", JSONObject.NULL)
        assertThrows(IllegalArgumentException::class.java) { video.build() }
    }

    @Test fun rejectsMissingReplayObject() {
        val fixture = replayCapture(false)
        fixture.header.getJSONObject("input").remove("replay_source")
        assertThrows(IllegalArgumentException::class.java) { fixture.build() }
    }

    @Test fun rejectsWrongTimeBasis() {
        val b = replayCapture(false).build().single()
        assertFalse(ReportSubmission.validSource(ReportBundle(JSONObject(b.data.toString()).put("time_basis", "camera_pts_us"))))
        assertFalse(ReportSubmission.validSource(ReportBundle(JSONObject(b.data.toString()).put("schema_version", "nova508.inspection_bundle.v1"))))
        b.data.remove("session_device_model")
        assertFalse(ReportSubmission.validSource(b))
    }

    @Test fun noPackAllowsPhotoEvidenceAndSendsAnExplicitMissingReason() {
        val b = replayCapture(false).build().single()
        assertTrue(ReportSubmission.ready(b, null, hasPack = false, includeIncomplete = false))
        assertFalse(ReportSubmission.ready(b, null, hasPack = true, includeIncomplete = false))
        val payload = JSONObject(ReportSubmission.encode(b, JSONObject().put("status", "ok"), "모델 없음", false).decodeToString())
        assertTrue(payload.has("explanation") && payload.isNull("explanation"))
        assertEquals("explanation_pack_absent", payload.getString("explanation_missing_reason"))
        assertEquals(b.id, payload.getJSONObject("bundle").getString("bundle_id"))
        val direct = Captures(listOf(0)).build().single()
        assertEquals("nova508.inspection_bundle.v1", direct.data.getString("schema_version"))
        assertFalse(direct.data.has("session_device_model"))
        assertFalse(direct.data.has("replay_source"))
        assertTrue(ReportSubmission.ready(direct, null, hasPack = false, includeIncomplete = false))
    }
}

package org.nova508.ondevice.demo

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.IOException
import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.file.Files
import java.util.concurrent.CancellationException

class DemoVideoTest {
    @get:Rule val tmp = TemporaryFolder()

    @Test fun videoConfigUsesEmbeddedModelAndOwnCaptureAtRealtimePace() {
        val config = DemoVideo.config("embedded/test/model.tflite", gpu = true)
        assertEquals("file_video", config.input)
        assertEquals("own_capture", config.origin)
        assertEquals("model", config.detector)
        assertEquals("stage-g-own-video", config.tag)
        assertEquals("embedded/test/model.tflite", config.model)
        assertEquals("realtime", config.pacing)
        assertTrue(config.overlay)
        assertFalse(config.saveEventFrames)
    }

    @Test fun clockDoesNotReleaseEarlyEvenIfSleepsEndEarly() {
        var now = 10_001L
        val clock = DemoVideoClock({ now }) { now += (it / 2).coerceAtLeast(1) }
        assertTrue(clock.await(100_000) { false })
        assertTrue(clock.await(122_225) { false })
        assertEquals(22_235_001L, now)
        assertEquals(22_225L, clock.lastIntervalUs)
        now += 450_000_000L
        val late = now
        assertTrue(clock.await(140_000) { false })
        assertEquals(late, now)
    }

    @Test fun slowModeDisablesRunnerFrameDropping() {
        val config = DemoVideo.config("embedded/test/model.tflite", gpu = false, slow = true)
        assertEquals("max", config.pacing)
        assertEquals("file_video", config.input)
    }

    @Test fun validationAcceptsOnlyReadableMp4BasenamesInTheAppDirectory() {
        val directory = tmp.newFolder()
        val allowed = File(directory, "Val_01-a.2.mp4").apply { writeBytes(byteArrayOf(1, 2)) }
        assertEquals(allowed, DemoValidationVideo.resolve(directory, allowed.name))
        for (name in listOf(null, "", ".mp4", "../a.mp4", "a..b.mp4", "x/a.mp4", "C:\\a.mp4",
            "한글.mp4", "a video.mp4", "a.mov", "a.MP4", "a.mp4\n")) {
            assertThrows("invalid name $name", IllegalArgumentException::class.java) {
                DemoValidationVideo.resolve(directory, name)
            }
        }
        assertThrows(IllegalStateException::class.java) { DemoValidationVideo.resolve(directory, "missing.mp4") }
        File(directory, "folder.mp4").mkdir()
        assertThrows(IllegalStateException::class.java) { DemoValidationVideo.resolve(directory, "folder.mp4") }
        val linked = File(directory, "linked.mp4")
        Files.createSymbolicLink(linked.toPath(), allowed.toPath())
        assertThrows(IllegalStateException::class.java) { DemoValidationVideo.resolve(directory, linked.name) }
    }

    @Test fun validationUsesSourceMetadataAndKeepsPlaybackSettings() {
        val file = tmp.newFile("val.mp4").apply { writeBytes(byteArrayOf(1, 2, 3)) }
        val info = DemoValidationVideo.inputInfo(JSONObject().put("width", 1920), file)
        assertEquals("validation_video", info.getString("kind"))
        assertEquals("val.mp4", info.getString("file"))
        assertEquals(3L, info.getLong("bytes"))
        assertEquals(1920, info.getInt("width"))
        val config = DemoVideo.config("embedded/test/model.tflite", gpu = true, slow = true, validation = true)
        assertEquals("file_video", config.input)
        assertEquals("aihub_71447", config.origin)
        assertEquals("max", config.pacing)
        assertFalse(config.saveEventFrames)
    }

    @Test fun cappedVideoSizePreservesAspectRatioAndSamplesStridedCrop() {
        assertEquals(DemoVideoSize(960, 540), DemoVideoSize.capped(1920, 1080, 640))
        assertEquals(DemoVideoSize(540, 960), DemoVideoSize.capped(1080, 1920, 960))
        assertEquals(DemoVideoSize(1280, 720), DemoVideoSize.capped(1920, 1080, 1280))
        assertEquals(DemoVideoSize(720, 1280), DemoVideoSize.capped(1080, 1920, 1280))
        assertEquals(DemoVideoSize(641, 359), DemoVideoSize.capped(641, 359, 1280))
        val source = ByteBuffer.wrap(ByteArray(65) { it.toByte() }).apply { position(1) }
        val pixels = ByteArray(4)
        DemoPlaneSamples(1, 0, 4, 4, 2, 2).copy(source, rowStride = 12, pixelStride = 2, pixels)
        assertArrayEquals(byteArrayOf(17, 21, 41, 45), pixels)
        assertEquals(1, source.position())
    }

    @Test fun clockStopsDuringLongGapAfterOneBoundedWait() {
        var now = 0L
        var cancelled = false
        val clock = DemoVideoClock({ now }) { now += it; cancelled = true }
        assertTrue(clock.await(0) { cancelled })
        assertFalse(clock.await(30_000_000) { cancelled })
        assertEquals(50_000_000L, now)
    }

    @Test fun cacheCopyUsesGeneratedNameAndClearsAbortedCopies() {
        val cache = tmp.newFolder()
        val bytes = byteArrayOf(1, 2, 3)
        val file = DemoVideo.copyToCache(cache, { false }) { bytes.inputStream() }
        assertArrayEquals(bytes, file.readBytes())
        assertTrue(file.name.startsWith("demo-video-"))

        assertThrows(CancellationException::class.java) {
            DemoVideo.copyToCache(cache, { true }) { bytes.inputStream() }
        }
        assertThrows(IOException::class.java) {
            DemoVideo.copyToCache(cache, { false }) {
                object : InputStream() {
                    override fun read(): Int = throw IOException("fixture read failure")
                }
            }
        }
        assertEquals(listOf(file), cache.listFiles()?.toList())
    }
}

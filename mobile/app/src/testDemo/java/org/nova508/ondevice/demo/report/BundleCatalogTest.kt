package org.nova508.ondevice.demo.report

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.awt.image.BufferedImage
import java.io.File
import java.util.concurrent.CancellationException
import javax.imageio.ImageIO

class BundleCatalogTest {
    @get:Rule val temp = TemporaryFolder()

    @Test fun readsClosedCameraSkipsOtherOriginsAndValidatesOriginalPhoto() {
        val c = Captures(listOf(0, 1_000_000))
        fun folder() = File(temp.root, c.sid)
        val dir = folder().apply { mkdir() }
        fun document(name: String, json: JSONObject) = File(dir,name).writeText(json.toString())
        document("header.json",c.header); document("footer.json",c.footer)
        File(dir,"frames.jsonl").writeText(c.frames.values.joinToString("\n") { frame ->
            JSONObject().put("i",frame.index).put("t_ns",frame.elapsed).put("pts_us",frame.pts)
                .put("src",JSONObject().put("w",100).put("h",50).put("ref",frame.ref))
                .put("dets",org.json.JSONArray()).toString()
        }+"\n")
        val photos = File(dir,"frames").apply { mkdir() }
        val sample = temp.newFile()
        ImageIO.write(BufferedImage(100,50,BufferedImage.TYPE_INT_RGB),"JPEG",sample)
        val sha = sample.digest()
        val saved = sample.copyTo(File(photos,"$sha.jpg"))
        c.events[0].getJSONObject("image").put("sha256",sha).put("bytes",saved.length())
        val catalog = BundleCatalog(temp.root, { sid, visit ->
            assertEquals(c.sid,sid)
            c.events.forEach { visit(it.getString("event_id"),it.toString()) }
        }) { f -> ImageIO.read(f)?.let { it.width to it.height } }
        fun scan() = catalog.scan({}, {})
        val valid = scan().bundles.single()
        catalog.confirmSource(valid)
        assertEquals(sha, valid.photos.single().getString("frame_sha256"))
        assertEquals(1, valid.data.getJSONObject("quality").getInt("missing_photos"))
        val changed = saved.readBytes().also { it[50] = (it[50].toInt() xor 1).toByte() }
        saved.writeBytes(changed)
        val corrupt = scan().bundles.single()
        assertTrue(corrupt.photos.isEmpty())
        assertEquals(1,corrupt.data.getJSONObject("quality").getInt("invalid_photos"))
        assertEquals(valid.id,corrupt.id)
        assertThrows(CancellationException::class.java) { catalog.scan({ throw CancellationException() }, {}) }
        c.header.getJSONObject("input").put("kind","validation_video"); document("header.json",c.header)
        assertTrue(scan().bundles.isEmpty())
        assertThrows(IllegalArgumentException::class.java) { catalog.confirmSource(valid) }
        c.header.getJSONObject("input").put("kind","camera"); document("header.json",c.header)
        File(dir,"footer.json").delete()
        assertTrue(scan().notes.single().contains("종료 기록 없음"))
    }
}

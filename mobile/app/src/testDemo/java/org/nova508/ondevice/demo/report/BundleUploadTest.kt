package org.nova508.ondevice.demo.report

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.IOException

class BundleUploadTest {
    @get:Rule val folder = TemporaryFolder()
    private val fixture = Captures(listOf(0,1000000,2000000))
    private val b = fixture.build().single()
    private val manifest = canonical(JSONObject().put("bundle",b.data).put("explanation_missing_reason","모델 없음")).toByteArray()
    private val sha = manifest.sha256()
    private val ids = fixture.blobs.map { it.sha256() }
    private val received = mutableListOf<String>()
    private fun receipt() = JSONObject().put("bundle_id",b.id).put("manifest_sha256",sha).put("report_id",16)
    private fun state() = JSONObject().put("bundle_id",b.id).put("manifest_sha256",sha).put("status","staged")
        .put("received_frame_sha256s", JSONArray(received)).put("missing_frame_sha256s",JSONArray(ids-received.toSet()))
    private fun original(id: String) = folder.root.resolve(id).apply { writeBytes(fixture.blobs[ids.indexOf(id)]) }
    @Test fun retryAfterFrameDisconnectAndLostCommitSendsOnlyWhatsMissing() {
        var staged = false
        var committed = false
        var disconnect = true
        var manifestPuts = 0
        var commits = 0
        val methods = mutableListOf<String>()
        val upload = BundleUpload(BundleWire { method, path, _, _, writer ->
            val bytes = ByteArrayOutputStream().also { writer?.invoke(it) }.toByteArray()
            methods += method
            when {
                path.endsWith("/status") -> when {
                    committed -> Reply(200,state().put("status","committed").put("receipt",receipt()))
                    staged -> Reply(200,state())
                    else -> Reply(404,null)
                }
                path.endsWith("/manifest") -> {
                    assertArrayEquals(manifest,bytes); staged = true; manifestPuts++; Reply(201,state())
                }
                path.endsWith("/commit") -> {
                    assertEquals(sha, JSONObject(String(bytes)).getString("manifest_sha256")); commits++; committed = true
                    throw IOException("lost commit response")
                }
                else -> {
                    val id = path.substringAfterLast('/')
                    assertEquals(id,bytes.sha256())
                    if (received.size == 1 && disconnect) { disconnect = false; throw IOException("cable") }
                    assertFalse(id in received); received += id; Reply(200,null)
                }
            }
        },folder.root)
        repeat(2) { assertThrows(IOException::class.java) { upload.send(b,manifest,::original) } }
        assertEquals(16,upload.send(b,manifest,{ error("already received") }).getInt("report_id"))
        assertEquals(1,manifestPuts); assertEquals(1,commits); assertEquals(ids,received)
        assertEquals(3,methods.count { it == "GET" })
        assertTrue(folder.root.list().orEmpty().none { it.startsWith("bundle-frame-") })
    }
    @Test fun tokenConflictBadDigestAndUnknownAttachmentFailBeforePhotoRead() {
        for (reply in listOf(Reply(401,null),Reply(403,null),Reply(409,null),Reply(200,state().put("manifest_sha256","0".repeat(64))),
            Reply(200,state().put("missing_frame_sha256s",JSONArray(listOf("0".repeat(64))))))) {
            var requests = 0
            val upload = BundleUpload(BundleWire { method,_,_,_,_ -> assertEquals("GET",method);requests++;reply },folder.root)
            assertThrows(Exception::class.java) { upload.send(b,manifest,{ error("unexpected file read") }) }
            assertEquals(1,requests)
        }
    }
    @Test fun changedPhotoNeverLeavesPhone() {
        var requests = 0
        val upload = BundleUpload(BundleWire { method,_,_,_,_ -> assertEquals("GET",method);requests++;Reply(200,state()) },folder.root)
        assertThrows(IllegalArgumentException::class.java) {
            upload.send(b,manifest,{ id -> original(id).apply { writeBytes(ByteArray(length().toInt())) } })
        }
        assertEquals(1,requests)
    }
}

package org.nova508.ondevice.demo

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.nova508.ondevice.EventGoldenV02ProducerTest
import org.nova508.ondevice.demo.delivery.*
import java.io.IOException
import java.net.SocketTimeoutException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class DeliverySenderTest {
    private val original = EventGoldenV02ProducerTest().buildCase("G-E1-001-01.json").stored.toByteArray()
    private val id = JSONObject(original.toString(Charsets.UTF_8)).getString("event_id")
    private val at = "2026-11-25T01:00:00.000000Z"
    private fun connection() = LoopbackConnection(8000, "fake-demo-token".toCharArray())
    private fun receipt(status: String = "created") = JSONObject().put("status", status).put("event_id", id)
        .put("server_seq", 17).put("body_sha256", "b".repeat(64)).put("received_at", at).toString().toByteArray()

    private class MemoryStore : DeliveryStore {
        val rows = linkedMapOf<String, DeliveryRecord>()
        val receipts = linkedMapOf<String, ServerReceipt>()
        var failBegin = false
        var failFinish = false
        var failVerify = false
        override fun get(id: String) = rows[id]
        @Synchronized override fun verifyBody(id: String, sha: String?): DeliveryRecord? {
            if (failVerify) throw IOException("fake-demo-token")
            return DeliveryRules.verifyBody(rows[id], sha).also { row -> row?.let { rows[id] = it } }
        }
        @Synchronized override fun begin(id: String, sha: String): DeliveryStart {
            if (failBegin) throw IOException("fake-demo-token")
            val start = DeliveryRules.begin(rows[id], id, sha, rows.values.any { it.state == DeliveryState.SENDING })
            start.record?.let { rows[id] = it }
            return start
        }
        @Synchronized override fun finish(record: DeliveryRecord) {
            if (failFinish) throw IOException("fake-demo-token")
            val old = requireNotNull(rows[record.eventId])
            check(old.state == DeliveryState.SENDING && old.attempts == record.attempts)
            record.receipt?.let { receipts[record.eventId] = it }
            rows[record.eventId] = record
        }
        override fun recoverSending() {
            rows.replaceAll { _, v -> if (v.state == DeliveryState.SENDING)
                v.copy(state = DeliveryState.UNCERTAIN, reason = DeliveryReason.INTERRUPTED) else v }
        }
    }

    private fun sender(store: MemoryStore, body: () -> ByteArray? = { original }, http: (ByteArray) -> HttpReply) =
        DeliverySender(store, { body() }, { _, bytes -> http(bytes) }, { at })

    private fun changedBodies(): List<ByteArray?> = listOf(
        original.toString(Charsets.UTF_8).replace("\"synthetic\"", "\"synthetic\" ").toByteArray(),
        "{".toByteArray(), original + ByteArray(64 * 1024) { 32 }, null)

    @Test fun lookupQuarantinesEveryChangedBodyAndPreservesReceiptHistory() {
        for (code in listOf(201, 500)) for (changed in changedBodies()) {
            val store = MemoryStore()
            var body: ByteArray? = original
            var calls = 0
            val s = sender(store, { body }) { calls++; HttpReply(code, receipt()) }
            val before = s.send(id, connection()).record!!
            body = changed
            val row = s.inspect(id)!!
            assertEquals(DeliveryState.QUARANTINED, row.state)
            assertEquals(DeliveryReason.BODY_CHANGED, row.reason)
            assertEquals(before.localBodySha256, row.localBodySha256)
            assertEquals(before.receipt, row.receipt)
            assertEquals(before.receipt, store.receipts[id])
            assertEquals(1, row.attempts)
            assertEquals(1, calls)
            assertFalse(DeliveryView.render(row).contains("서버 수신: 수신 완료"))
            assertTrue(DeliveryView.render(row).contains("현재 본문 수신 미확인"))
            assertFalse(DeliveryView.canSend(row))
            body = original // 격리는 복구된 바이트나 재선택으로 해제하지 않는다.
            assertEquals(DeliveryState.QUARANTINED, s.send(id, connection()).record!!.state)
            assertEquals(1, calls)
        }
    }

    @Test fun sendChecksPinnedBytesBeforeEligibilityAndTerminalStates() {
        for (code in listOf(201, 500)) for (changed in changedBodies()) {
            val store = MemoryStore()
            var body: ByteArray? = original
            var calls = 0
            val s = sender(store, { body }) { calls++; HttpReply(code, receipt()) }
            val before = s.send(id, connection()).record!!
            body = changed
            val row = s.send(id, connection()).record!!
            assertEquals(DeliveryState.QUARANTINED, row.state)
            assertEquals(DeliveryReason.BODY_CHANGED, row.reason)
            assertEquals(before.receipt, row.receipt)
            assertEquals(before.receipt, store.receipts[id])
            assertEquals(before.localBodySha256, row.localBodySha256)
            assertEquals(1, row.attempts)
            assertEquals(1, calls)
        }
    }

    @Test fun unchangedAckRemainsConfirmedWithoutAnotherRequest() {
        val store = MemoryStore()
        var calls = 0
        val s = sender(store) { calls++; HttpReply(201, receipt()) }
        val before = s.send(id, connection()).record!!
        assertEquals(before, s.inspect(id))
        assertEquals(before, s.send(id, connection()).record)
        assertTrue(DeliveryView.render(s.inspect(id)).contains("서버 수신: 수신 완료"))
        assertEquals(1, calls)
    }

    @Test fun pinnedMismatchPrecedesSendingQuarantineAndGlobalBusy() {
        for (state in DeliveryState.entries) {
            val row = DeliveryRecord(id, DeliveryRules.sha256(original), 1, state)
            val result = DeliveryRules.begin(row, id, "c".repeat(64), anySending = true)
            assertFalse(result.claimed)
            assertEquals(DeliveryState.QUARANTINED, result.record!!.state)
            assertEquals(DeliveryReason.BODY_CHANGED, result.record!!.reason)
            assertEquals(row.localBodySha256, result.record!!.localBodySha256)
        }
    }

    @Test fun changeDuringHttpCannotReturnCurrentAckAndKeepsOldReceipt() {
        val store = MemoryStore()
        var body = original
        val s = sender(store, { body }) { body = "{".toByteArray(); HttpReply(201, receipt()) }
        val row = s.send(id, connection()).record!!
        assertEquals(DeliveryState.QUARANTINED, row.state)
        assertEquals(DeliveryReason.BODY_CHANGED, row.reason)
        assertNotNull(row.receipt)
        assertEquals(row.receipt, store.receipts[id])
    }

    @Test fun failedBodyReadOrQuarantineWriteNeverExposesOldAck() {
        val store = MemoryStore()
        val s = sender(store) { HttpReply(201, receipt()) }
        s.send(id, connection())
        val unreadable = sender(store, { throw IOException("fake-demo-token") }) { error("must not send") }
        assertThrows(IOException::class.java) { unreadable.inspect(id) }
        assertEquals(DeliveryResult(problem = DeliveryReason.STORAGE), unreadable.send(id, connection()))
        store.failVerify = true
        assertThrows(IOException::class.java) { s.inspect(id) }
        assertEquals(DeliveryResult(problem = DeliveryReason.STORAGE), s.send(id, connection()))
    }

    @Test fun createdAndDuplicateRequireReceiptsAndKeepServerHashSeparate() {
        for ((code, status) in listOf(201 to "created", 200 to "duplicate")) {
            val store = MemoryStore()
            var calls = 0
            val s = sender(store) { wire ->
                calls++
                assertEquals(1, store.get(id)!!.attempts)
                assertEquals(DeliveryState.SENDING, store.get(id)!!.state)
                assertTrue(wire.toString(Charsets.UTF_8).startsWith(original.toString(Charsets.UTF_8).dropLast(1)))
                val delivery = JSONObject(wire.toString(Charsets.UTF_8)).getJSONObject("delivery")
                assertEquals("post_landing_sync", delivery.getString("mode"))
                HttpReply(code, receipt(status))
            }
            val result = s.send(id, connection())
            assertEquals(DeliveryState.ACKED, result.record!!.state)
            assertEquals(status, store.receipts[id]!!.status)
            assertNotEquals(store.get(id)!!.localBodySha256, store.receipts[id]!!.bodySha256)
            assertEquals(17L, store.receipts[id]!!.serverSeq)
            assertEquals(at, store.receipts[id]!!.receivedAt)
            assertArrayEquals(original, EventGoldenV02ProducerTest().buildCase("G-E1-001-01.json").stored.toByteArray())
            s.send(id, connection())
            assertEquals(1, calls) // ack를 다시 탭해도 재전송하지 않음
        }
    }

    @Test fun statusMatrixIsManualOnlyAndDoesNotPersistResponseText() {
        for ((code, state) in listOf(401 to DeliveryState.SETTINGS_REQUIRED, 403 to DeliveryState.SETTINGS_REQUIRED,
            409 to DeliveryState.QUARANTINED, 413 to DeliveryState.QUARANTINED, 422 to DeliveryState.QUARANTINED,
            500 to DeliveryState.UNCERTAIN, 503 to DeliveryState.UNCERTAIN, 302 to DeliveryState.UNCERTAIN)) {
            val store = MemoryStore()
            var calls = 0
            val s = sender(store) { calls++; HttpReply(code, "fake-demo-token response".toByteArray()) }
            val result = s.send(id, connection())
            assertEquals(state, result.record!!.state)
            assertEquals(1, calls)
            assertEquals(1, result.record!!.attempts)
            assertFalse(result.toString().contains("fake-demo-token"))
            assertTrue(store.receipts.isEmpty())
            if (state == DeliveryState.QUARANTINED) { s.send(id, connection()); assertEquals(1, calls) }
        }
    }

    @Test fun timeoutAndIoFailureStayUncertainUntilManualRetry() {
        for (error in listOf(SocketTimeoutException("fake-demo-token"), IOException("fake-demo-token"))) {
            val store = MemoryStore()
            val wires = mutableListOf<ByteArray>()
            val s = sender(store) { bytes ->
                wires += bytes
                if (wires.size == 1) throw error else HttpReply(200, receipt("duplicate"))
            }
            val first = s.send(id, connection())
            assertEquals(DeliveryState.UNCERTAIN, first.record!!.state)
            assertEquals(1, wires.size)
            assertFalse(first.toString().contains("fake-demo-token"))
            assertEquals(DeliveryState.ACKED, s.send(id, connection()).record!!.state)
            assertEquals(2, store.get(id)!!.attempts)
            val p = original.toString(Charsets.UTF_8).dropLast(1)
            assertTrue(wires.all { it.toString(Charsets.UTF_8).startsWith(p + ",\"delivery\":" ) })
            assertEquals(listOf(1, 2), wires.map { JSONObject(it.toString(Charsets.UTF_8)).getJSONObject("delivery").getInt("attempt") })
        }
    }

    @Test fun malformedReceiptsNeverAck() {
        val mutations: List<(JSONObject) -> Unit> = listOf(
            { it.put("status", "duplicate") }, { it.put("event_id", "00000000-0000-4000-8000-000000000000") },
            { it.remove("server_seq") }, { it.put("server_seq", "17") }, { it.put("server_seq", 0) },
            { it.put("server_seq", 1.5) }, { it.remove("body_sha256") }, { it.put("body_sha256", "bad") },
            { it.remove("received_at") }, { it.put("received_at", "2026-99-99T00:00:00Z") },
            { it.put("received_at", "2026-11-25T00:00:00") })
        val bad = mutations.map { mutate -> JSONObject(receipt().toString(Charsets.UTF_8)).also(mutate).toString().toByteArray() } +
            listOf("{}".toByteArray(), "not json".toByteArray(), receipt() + " trailing".toByteArray(),
                receipt().toString(Charsets.UTF_8).replace("\"status\":", "\"status\":\"created\",\"status\":").toByteArray(),
                byteArrayOf(0xff.toByte()), ByteArray(20_000))
        for (raw in bad) {
            val store = MemoryStore()
            assertEquals(DeliveryState.UNCERTAIN, sender(store) { HttpReply(201, raw) }.send(id, connection()).record!!.state)
            assertTrue(store.receipts.isEmpty())
        }
        val store = MemoryStore()
        assertEquals(DeliveryState.UNCERTAIN, sender(store) { HttpReply(200, receipt("created")) }.send(id, connection()).record!!.state)
    }

    /** 생산 본문의 바이트 모양을 유지한 채 출처 값만 바꾼다(다시 직렬화하면 본문 형식 검사에 걸린다). */
    private fun withOrigin(value: String): ByteArray {
        val text = original.toString(Charsets.UTF_8)
        val field = "\"data_origin\":\"synthetic\""
        check(text.split(field).size == 2) { "golden body must carry data_origin exactly once" }
        return text.replace(field, "\"data_origin\":\"$value\"").toByteArray()
    }

    @Test fun ownCaptureBodyIsSentUnderTheSameRules() {
        val own = withOrigin("own_capture")
        val store = MemoryStore()
        var wire: ByteArray? = null
        val result = sender(store, { own }) { wire = it; HttpReply(201, receipt()) }.send(id, connection())
        assertNull(result.problem)
        assertEquals(DeliveryState.ACKED, result.record!!.state)
        assertEquals("own_capture", JSONObject(wire!!.toString(Charsets.UTF_8)).getString("data_origin"))
        assertEquals(1, result.record!!.attempts)
    }

    @Test fun v0MissingWrongIdAndDisallowedOriginBodiesAreNotSent() {
        val bad = listOf(null, original.toString(Charsets.UTF_8).replace("v0.2", "v0").toByteArray(),
            original.toString(Charsets.UTF_8).replace(id, "00000000-0000-4000-8000-000000000000").toByteArray(),
            withOrigin("aihub_71447"), withOrigin("field"), withOrigin(""))
        for (body in bad) {
            val store = MemoryStore()
            val result = sender(store, { body }) { error("must not send") }.send(id, connection())
            assertNotNull(result.problem)
            assertTrue(store.rows.isEmpty())
        }
    }

    @Test fun changedBodyCannotBeSentOnRetry() {
        val store = MemoryStore()
        var body = original
        var calls = 0
        val s = sender(store, { body }) { calls++; HttpReply(500, byteArrayOf()) }
        s.send(id, connection())
        body = original.toString(Charsets.UTF_8).replace("\"data_origin\":\"synthetic\"", "\"data_origin\":\"synthetic\" ").toByteArray()
        assertFalse(body.contentEquals(original))
        assertEquals(DeliveryState.QUARANTINED, s.send(id, connection()).record!!.state)
        assertEquals(1, calls)
    }

    @Test fun duplicateTapsAreRejectedWhileOneRequestIsInFlight() {
        val store = MemoryStore()
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val s = sender(store) { entered.countDown(); check(release.await(3, TimeUnit.SECONDS)); HttpReply(201, receipt()) }
        val worker = Thread { s.send(id, connection()) }
        worker.start()
        try {
            assertTrue(entered.await(3, TimeUnit.SECONDS))
            assertEquals(DeliveryReason.BUSY, s.send(id, connection()).problem)
            assertEquals(1, store.get(id)!!.attempts)
        } finally { release.countDown(); worker.join(3000) }
        assertEquals(DeliveryState.ACKED, store.get(id)!!.state)
    }

    @Test fun sendingRecoveryRequiresANewManualSendAndKeepsAttemptCount() {
        val store = MemoryStore()
        store.begin(id, DeliveryRules.sha256(original))
        store.recoverSending()
        assertEquals(DeliveryReason.INTERRUPTED, store.get(id)!!.reason)
        assertEquals(1, store.get(id)!!.attempts)
        val s = sender(store) { HttpReply(200, receipt("duplicate")) }
        assertEquals(DeliveryState.ACKED, s.send(id, connection()).record!!.state)
        assertEquals(2, store.get(id)!!.attempts)
    }

    @Test fun storageFailuresDoNotSendOrPretendToHaveSavedAReceipt() {
        val before = MemoryStore().apply { failBegin = true }
        assertEquals(DeliveryReason.STORAGE, sender(before) { error("must not send") }.send(id, connection()).problem)
        val after = MemoryStore().apply { failFinish = true }
        assertEquals(DeliveryReason.STORAGE, sender(after) { HttpReply(201, receipt()) }.send(id, connection()).problem)
        assertEquals(DeliveryState.SENDING, after.get(id)!!.state)
        assertTrue(after.receipts.isEmpty())
    }

    @Test fun demoWireLimitIncludesDeliveryAndLeavesQueueBytesAlone() {
        val store = MemoryStore()
        val text = original.toString(Charsets.UTF_8)
        // JSON 공백으로 원문을 한도 직전까지 키운다. 생산자 prefix/tail은 그대로다.
        val body = text.replace("\"data_origin\":", " ".repeat(64 * 1024 - original.size - 1) + "\"data_origin\":").toByteArray()
        assertEquals(64 * 1024 - 1, body.size)
        val before = body.copyOf()
        assertEquals(DeliveryReason.LOCAL_TOO_LARGE, sender(store, { body }) { error("must not send") }.send(id, connection()).problem)
        assertArrayEquals(before, body)
        assertTrue(store.rows.isEmpty())
    }

    @Test fun authenticationRetryUsesNewMemoryTokenAndSameBody() {
        val store = MemoryStore()
        val tokens = mutableListOf<String>()
        val s = DeliverySender(store, { original }, { settings, wire ->
            tokens += settings.authorization()
            assertFalse(wire.toString(Charsets.UTF_8).contains("fake-"))
            if (tokens.size == 1) HttpReply(401, byteArrayOf()) else HttpReply(201, receipt())
        }, { at })
        LoopbackConnection(8000, "fake-first".toCharArray()).use { assertEquals(DeliveryState.SETTINGS_REQUIRED, s.send(id, it).record!!.state) }
        assertEquals(1, tokens.size)
        LoopbackConnection(8000, "fake-second".toCharArray()).use { assertEquals(DeliveryState.ACKED, s.send(id, it).record!!.state) }
        assertEquals(listOf("Bearer fake-first", "Bearer fake-second"), tokens)
        assertEquals(2, store.get(id)!!.attempts)
        assertFalse(store.rows.toString().contains("fake-"))
    }

    @Test fun persistedSendingAndAttemptLimitCannotBeSentByAnotherSender() {
        val store = MemoryStore()
        val sha = DeliveryRules.sha256(original)
        store.begin(id, sha)
        assertEquals(DeliveryReason.BUSY, sender(store) { error("must not send") }.send(id, connection()).problem)
        store.rows[id] = DeliveryRecord(id, sha, Int.MAX_VALUE, DeliveryState.UNCERTAIN)
        val result = sender(store) { error("must not send") }.send(id, connection())
        assertEquals(DeliveryState.QUARANTINED, result.record!!.state)
        assertEquals(DeliveryReason.ATTEMPT_LIMIT, result.record!!.reason)
        assertEquals(Int.MAX_VALUE, result.record!!.attempts)
    }
}

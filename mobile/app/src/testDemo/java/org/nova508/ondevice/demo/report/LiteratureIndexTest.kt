package org.nova508.ondevice.demo.report

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CancellationException

class LiteratureIndexTest {
    @get:Rule val tmp = TemporaryFolder()
    private fun metadata(ids: List<String>) = tmp.newFile().apply {
        writeText(ids.joinToString("\n") { id ->
            JSONObject().put("chunk_id",id).put("doc_id","SYN").put("pdf_page",2).put("printed_page","i")
                .put("section",JSONObject.NULL).put("original","시험 원문  $id").put("review_status","unreviewed").toString()
        })
    }
    private val query = floatArrayOf(1f,0f)
    @Test fun ranksAllRowsInEachDtypePreservingPageAndVerbatimText() {
        // Duplicated directions at different magnitudes tie. The best directions occur after the first k rows.
        val rows = listOf(0 to 1, -1 to 0, 1 to 0, 2 to 0)
        val ids = listOf("c","b","z","a")
        val meta = metadata(ids)
        for (type in VectorDtype.values()) {
            val buf = ByteBuffer.allocate(rows.size * 2 * type.bytes).order(ByteOrder.LITTLE_ENDIAN)
            for (row in rows) for (x in row.toList()) when(type) {
                VectorDtype.FLOAT32_LE -> buf.putFloat(x.toFloat())
                VectorDtype.INT8 -> buf.put(x.toByte())
                VectorDtype.FLOAT16_LE -> buf.putShort(mapOf(-1 to 0xbc00,0 to 0,1 to 0x3c00,2 to 0x4000).getValue(x).toShort())
            }
            val vectors = tmp.newFile().apply { writeBytes(buf.array()) }
            val index = LiteratureIndex.load(vectors, meta, 2, type.wire)
            val top = index.topK(query,2)
            assertEquals(listOf("a","z"),top.map { it.chunk.id })
            assertEquals(listOf("a","z","c","b"),index.topK(query,100).map { it.chunk.id })
            assertEquals(1.0,top.first().cosine,0.0)
            assertEquals("시험 원문  a",top.first().chunk.original)
            assertEquals(2,top.first().chunk.pdfPage)
            assertEquals("i",top.first().chunk.printedPage)
            assertNull(top.first().chunk.section)
            assertEquals("unreviewed",top.first().chunk.reviewStatus)
            assertThrows(CancellationException::class.java) { index.topK(query,1) { true } }
        }
    }
    @Test fun rejectsCorruptLastRowEvenIfFirstRowWins() {
        val meta = metadata(listOf("a","b"))
        for (bad in listOf(0,0x7e00,0x7c00)) {
            val raw = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putShort(0x3c00).putShort(bad.toShort()).array()
            val index = LiteratureIndex.load(tmp.newFile().apply { writeBytes(raw) },meta,1,"float16-le")
            assertThrows(IllegalArgumentException::class.java) { index.topK(floatArrayOf(1f),1) }
        }
    }
    @Test fun rejectsLengthDimensionMetadataDuplicatesAndBadQuery() {
        val vec = tmp.newFile().apply { writeBytes(byteArrayOf(1,0,0,1)) }
        val meta = metadata(listOf("a","b"))
        val index = LiteratureIndex.load(vec,meta,2,"int8")
        assertThrows(IllegalArgumentException::class.java) { LiteratureIndex.load(vec,metadata(listOf("a","a")),2,"int8") }
        assertThrows(IllegalArgumentException::class.java) { LiteratureIndex.load(vec,meta,3,"int8") }
        for (q in listOf(floatArrayOf(1f),floatArrayOf(0f,0f),floatArrayOf(Float.NaN,0f))) {
            assertThrows(IllegalArgumentException::class.java) { index.topK(q,1) }
        }
        vec.appendBytes(byteArrayOf(1))
        assertThrows(IllegalArgumentException::class.java) { index.topK(query,1) }
    }
}

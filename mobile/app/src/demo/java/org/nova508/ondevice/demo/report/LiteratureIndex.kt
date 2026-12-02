package org.nova508.ondevice.demo.report

import org.json.JSONObject
import java.io.DataInputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.PriorityQueue
import java.util.concurrent.CancellationException
import kotlin.math.sqrt

/** Page numbers are one-based PDF pages; original text remains local with its own review status. */
internal data class LiteratureChunk(
    val id: String, val document: String, val pdfPage: Int, val section: String?, val original: String,
    val printedPage: String? = null, val reviewStatus: String = "unreviewed",
) {
    init {
        require(id.isNotBlank() && document.isNotBlank() && pdfPage > 0 && original.isNotBlank() && reviewStatus.isNotBlank())
    }
    companion object {
        fun fromJson(row: JSONObject): LiteratureChunk {
            fun text(key: String) = row.get(key) as String
            fun optional(key: String) = if (row.isNull(key)) null else text(key)
            return LiteratureChunk(text("chunk_id"), text("doc_id"), row.get("pdf_page") as Int,
                optional("section"), text("original"), optional("printed_page"), optional("review_status") ?: "unreviewed")
        }
    }
}

internal enum class VectorDtype(val wire: String, val bytes: Int) {
    FLOAT32_LE("float32-le", 4), FLOAT16_LE("float16-le", 2), INT8("int8", 1);

    fun next(buffer: ByteBuffer): Double = when (this) {
        FLOAT32_LE -> buffer.float.toDouble()
        INT8 -> buffer.get().toDouble() // symmetric int8: a positive per-row scale cancels in cosine
        FLOAT16_LE -> {
            val bits = buffer.short.toInt() and 0xffff
            val exp = (bits ushr 10) and 31
            val fraction = bits and 1023
            require(exp != 31) { "문헌 벡터에 비유한 값이 있습니다" }
            val magnitude = if (exp == 0) Math.scalb(fraction.toDouble(), -24)
                else Math.scalb(1024.0 + fraction, exp - 25)
            if (bits and 0x8000 != 0) -magnitude else magnitude
        }
    }

    companion object {
        fun parse(name: String) = values().single { it.wire == name }
    }
}

/** The metadata order defines the vector rows. Scan one vector at a time and retain only k hits. */
internal class LiteratureIndex(private val file: File, private val dimension: Int, private val dtype: VectorDtype,
                               chunks: List<LiteratureChunk>) {
    data class Hit(val chunk: LiteratureChunk, val cosine: Double)
    private val rows = chunks.toList()
    val size: Int get() = rows.size
    fun chunkAt(row: Int): LiteratureChunk = rows[row]
    private val rowBytes: Int
    init {
        require(dimension in 1..1024 && rows.isNotEmpty())
        require(rows.map { it.id }.toSet().size == rows.size) { "문헌 조각 ID 중복" }
        rowBytes = dimension * dtype.bytes
        require(file.isFile && file.length() == rows.size.toLong() * rowBytes) { "문헌 벡터·조각 수 불일치" }
    }

    fun topK(query: FloatArray, k: Int, cancelled: () -> Boolean = { false }): List<Hit> {
        require(k > 0 && query.size == dimension)
        val queryNorm = sqrt(query.sumOf { it.toDouble() * it })
        require(queryNorm.isFinite() && queryNorm > 0)
        val order = compareByDescending<Hit> { it.cosine }.thenBy { it.chunk.id }
        val best = PriorityQueue<Hit>(minOf(k, rows.size), order.reversed())
        val raw = ByteArray(rowBytes)
        val values = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        DataInputStream(file.inputStream().buffered()).use { input ->
            for (chunk in rows) {
                if (cancelled()) throw CancellationException()
                input.readFully(raw)
                values.rewind()
                var square = 0.0
                var dot = 0.0
                for (component in query) {
                    val v = dtype.next(values)
                    square += v * v
                    dot += component * v
                }
                require(square.isFinite() && square > 0) { "문헌 벡터의 크기가 올바르지 않습니다" }
                val hit = Hit(chunk, (dot / (queryNorm * sqrt(square))).coerceIn(-1.0, 1.0))
                if (best.size < k) best.add(hit)
                else if (order.compare(hit, best.peek()) < 0) {
                    best.remove()
                    best.add(hit)
                }
            }
            require(input.read() == -1) { "문헌 벡터에 여분 바이트가 있습니다" }
        }
        return best.sortedWith(order)
    }

    companion object {
        fun load(vectors: File, metadata: File, dimension: Int, dtype: String): LiteratureIndex {
            val rows = metadata.useLines { lines -> lines.map { LiteratureChunk.fromJson(JSONObject(it)) }.toList() }
            return LiteratureIndex(vectors, dimension, VectorDtype.parse(dtype), rows)
        }
    }
}

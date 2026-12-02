package org.nova508.ondevice.demo.report

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** The release file binds the published manifests, vector data and the model used to query it. */
internal class ReportCorpus private constructor(
    val releaseSha: String, val embedding: File, val index: LiteratureIndex, val probeRows: List<Int>,
) {
    companion object {
        fun open(release: JSONObject, releaseSha: String, runtime: String,
                 install: (name: String, sha: String, size: Long?) -> File): ReportCorpus {
            val files = release.getJSONObject("files")
            fun asset(name: String): File {
                val pin = files.getJSONObject(name)
                return install("corpus/$name", pin.getString("sha256"), pin.getLong("bytes"))
            }
            val extraction = JSONObject(asset("MANIFEST.json").readText())
            val vector = JSONObject(asset("index/MANIFEST.json").readText())
            val rows = release.getInt("rows")
            val model = release.getString("embedding_sha256")
            require(extraction.getString("schema") == "nova508.report6-corpus-extraction.v1" &&
                vector.getString("schema") == "nova508.report6-corpus-index.v1" &&
                vector.getString("runtime_revision") == runtime &&
                vector.getString("extraction_manifest_sha256") == files.getJSONObject("MANIFEST.json").getString("sha256") &&
                vector.getString("chunks_sha256") == files.getJSONObject("chunks.jsonl").getString("sha256"))
            for (manifest in listOf(extraction, vector)) {
                require(manifest.getInt("rows") == rows && manifest.getInt("dimension") == 1024 &&
                    manifest.getString("vector_format") == "float16-le" && manifest.getString("embedding_gguf_sha256") == model &&
                    manifest.getString("embedding_model_id") == "Qwen/Qwen3-Embedding-0.6B" &&
                    manifest.getString("embedding_revision") == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3" &&
                    manifest.getString("embedding_quantization") == "Q4_K_M" &&
                    manifest.getString("pooling") == "last" && manifest.getInt("eos") == 151645 &&
                    manifest.getString("normalization") == "L2" && manifest.getLong("expected_vector_bytes") == rows.toLong() * 2048)
            }
            fun match(descriptor: JSONObject, name: String, key: String = name) {
                val listed = descriptor.getJSONObject("files").getJSONObject(name)
                val approved = files.getJSONObject(key)
                require(listed.getString("sha256") == approved.getString("sha256") &&
                    listed.getLong("bytes") == approved.getLong("bytes"))
            }
            match(extraction, "DOCUMENTS.json")
            match(extraction, "chunks.jsonl")
            match(vector, "vectors.f16le", "index/vectors.f16le")
            asset("DOCUMENTS.json")
            val index = LiteratureIndex.load(asset("index/vectors.f16le"), asset("chunks.jsonl"), 1024, "float16-le")
            require(index.size == rows && (0 until rows).all { index.chunkAt(it).reviewStatus == "unreviewed" })
            val probes = release.getJSONArray("probe_rows").let { ids -> List(ids.length()) { ids.getInt(it) } }
            require(probes == listOf(0, rows / 2, rows - 1))
            val embedding = install("embedding-Q4_K_M.gguf", model, null)
            return ReportCorpus(releaseSha, embedding, index, probes)
        }
    }
}

internal fun List<LiteratureIndex.Hit>.probeHits(): JSONArray = JSONArray(map { hit ->
    JSONObject().put("chunk_id", hit.chunk.id).put("cosine", hit.cosine)
})

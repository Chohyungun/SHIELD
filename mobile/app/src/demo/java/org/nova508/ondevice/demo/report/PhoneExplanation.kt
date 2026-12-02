package org.nova508.ondevice.demo.report

import android.app.ActivityManager
import android.content.Context
import android.os.Debug
import android.util.AtomicFile
import android.util.Base64
import android.util.Log
import org.nova508.ondevice.BuildConfig
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.time.Instant
import java.util.UUID
import java.util.concurrent.CancellationException
import java.util.concurrent.TimeoutException

/** Send report6-call.v1 requests to the arm64 CLI installed with the signed APK. */
internal class PhoneExplanation(private val context: Context) {
    data class Result(val label: String, val block: JSONObject?)
    private val manager = context.getSystemService(ActivityManager::class.java)
    private fun memoryLow() = ActivityManager.MemoryInfo().also(manager::getMemoryInfo).lowMemory
    private val assets = context.assets
    val mode = GenerationMode.parse(BuildConfig.REPORT6_MODE)
    val profile by lazy {
        assets.open("report6-profile.json").bufferedReader().use { GenerationProfile(JSONObject(it.readText())) }
    }
    private val root = File(context.noBackupFilesDir, "report6")
    private data class Pack(val dir: File, val cli: File, val manifest: JSONObject, val sha: String,
                            val rows: List<ReportLanguage.Entry>, val vectors: List<FloatArray>, val system: String)
    private var loaded: Pack? = null
    private fun included() = BuildConfig.REPORT6_PINS.isNotEmpty()
    private fun pins() = assets.open("report6-pins.json").use { stream ->
        val bytes = stream.readBytes()
        require(bytes.sha256() == BuildConfig.REPORT6_PINS)
        JSONObject(String(bytes, Charsets.UTF_8))
    }
    private fun assetJson(name: String, expected: String): JSONObject {
        val raw = assets.open("report6/$name").use { it.readBytes() }
        require(raw.sha256() == expected)
        return JSONObject(String(raw, Charsets.UTF_8))
    }

    private fun verifiedManifest(pins: JSONObject): JSONObject {
        val sha = pins.getString("manifest_sha256")
        require(hashPattern.matches(sha))
        val manifest = assetJson("MANIFEST.json", sha)
        profile.verify(manifest, mode)
        require(manifest.getString("schema") == "nova508.llm.report6-assets.v1" &&
            manifest.getString("class_map_version") == REPORT_CLASS_MAP &&
            hashPattern.matches(manifest.getString("detector_sha256")))
        return manifest
    }

    val generatorRunId: String? by lazy {
        if (!included()) null else runCatching {
            verifiedManifest(pins()).getJSONObject("generation").getString("sft_run_id")
        }.getOrNull()
    }

    private fun generationOnly(manifest: JSONObject): Boolean =
        mode == GenerationMode.REHEARSAL &&
            manifest.getJSONObject("asset_files").keys().asSequence().toSet() == generationRoles

    /** Read only the signed index for the human's scope selection. No model loading on the UI thread. */
    fun scopes(): Map<String, String> {
        if (!included()) return emptyMap()
        val manifest = verifiedManifest(pins())
        if (generationOnly(manifest)) return emptyMap()
        return entries(manifest).groupBy { it.scopeId }.mapValues { (_, rows) -> rows.map { it.scope }.distinct().joinToString(" / ") }
    }
    private fun entries(m: JSONObject): List<ReportLanguage.Entry> =
        assetJson("entries.json", m.getJSONObject("asset_files").getString("entries")).getJSONArray("entries").objects()
            .map(ReportLanguage.Entry::parse).also { rows ->
                require(rows.size == m.getInt("rows") && rows.map { it.id } == rows.map { it.id }.distinct().sorted())
            }

    private fun checkedCli(pins: JSONObject): File {
        val lib = File(context.applicationInfo.nativeLibraryDir)
        val cli = File(lib, "libnova508_report6_cli.so")
        require(cli.canExecute() && cli.digest() == pins.getString("cli_sha256") &&
            File(lib, "libnova508_report6.so").digest() == pins.getString("native_sha256"))
        return cli
    }

    private fun installAsset(directory: File, name: String, expected: String, size: Long?, cancel: () -> Boolean): File {
        if (cancel()) throw CancellationException()
        require(hashPattern.matches(expected))
        val dst = File(directory, name)
        if (dst.isFile && (size == null || dst.length() == size) && dst.digest() == expected) return dst
        check(dst.parentFile!!.let { it.isDirectory || it.mkdirs() })
        val tmp = File(directory, "$name.part")
        try {
            val md = java.security.MessageDigest.getInstance("SHA-256")
            assets.open("report6/$name").use { input -> tmp.outputStream().use { out ->
                val buf = ByteArray(262144)
                while (true) {
                    if (cancel()) throw CancellationException()
                    val read = input.read(buf)
                    if (read < 0) break
                    md.update(buf, 0, read)
                    out.write(buf, 0, read)
                }
            } }
            require((size == null || tmp.length() == size) && md.digest().joinToString("") { "%02x".format(it) } == expected)
            Files.move(tmp.toPath(), dst.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
            return dst
        } finally { tmp.delete() }
    }

    private fun load(pins: JSONObject, m: JSONObject, cancel: () -> Boolean, progress: (String) -> Unit): Pack {
        loaded?.let { return it }
        val sha = pins.getString("manifest_sha256")
        val files = m.getJSONObject("asset_files")
        val generationOnly = generationOnly(m)
        require(m.getJSONArray("class_ids").let { it.length() == 2 && it.getString(0) == "302" && it.getString(1) == "303" })
        if (!generationOnly) {
            require(m.getInt("dimension") == 1024 && m.getString("vector_format") == "float32-le" &&
                m.getDouble("min_cosine") in -1.0..1.0 && m.getString("embedding_model_id") == "Qwen/Qwen3-Embedding-0.6B" &&
                m.getString("embedding_revision") == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3" &&
                m.getString("embedding_pooling") == "last" && m.getInt("embedding_eos") == 151645 &&
                m.getString("embedding_normalize") == "L2" && files.getString("embedding") == EMBEDDING)
        }
        val gen = m.getJSONObject("generation")
        val selected = if (generationOnly) assetNames.filterKeys { it in generationRoles } else assetNames
        require(gen.getString("gguf_sha256") == files.getString("generation") && files.keys().asSequence().toSet() == selected.keys)
        val directory = File(root, sha)
        val cli = checkedCli(pins)
        for ((role, name) in selected) {
            progress("자산 확인 · $name")
            installAsset(directory, name, files.getString(role), null, cancel)
        }
        val prompt = JSONObject(File(directory, "PROMPT.json").readText())
        require(!prompt.getBoolean("thinking") && canonical(prompt).toByteArray().sha256() == gen.getString("prompt_template_sha"))
        if (generationOnly) return Pack(directory, cli, m, sha, emptyList(), emptyList(), prompt.getString("system"))
            .also { loaded = it }
        val rows = entries(m)
        val raw = File(directory, "vectors.f32")
        require(raw.length() == rows.size.toLong()*4096)
        val bytes = ByteBuffer.wrap(raw.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val vectors = rows.map { FloatArray(1024) { bytes.float }.also { ReportLanguage.norm(it) } }
        return Pack(directory, cli, m, sha, rows, vectors, prompt.getString("system")).also { loaded = it }
    }

    private var corpus: ReportCorpus? = null

    private fun loadCorpus(pins: JSONObject, cancel: () -> Boolean): ReportCorpus {
        corpus?.let { return it }
        require(BuildConfig.REPORT6_HAS_CORPUS)
        verifiedManifest(pins)
        val sha = pins.getString("corpus_release_sha256")
        val release = assets.open("report6-corpus-release.json").use { it.readBytes() }
        require(release.sha256() == sha)
        val directory = File(root, pins.getString("manifest_sha256"))
        return ReportCorpus.open(JSONObject(String(release, Charsets.UTF_8)), sha, profile.runtimeRevision) { name, expected, size ->
            installAsset(directory, name, expected, size, cancel)
        }.also { corpus = it }
    }

    private fun queryCorpus(corpus: ReportCorpus, cli: File, query: String, cancel: () -> Boolean):
            Pair<ByteArray, List<LiteratureIndex.Hit>> {
        require(query.isNotBlank() && query.toByteArray().size <= 480)
        val raw = runModel(cli, corpus.embedding, "embed", query, cancel)
        return raw to corpus.index.topK(decodeEmbedding(raw), 4, cancel)
    }

    fun searchCorpus(query: String, cancel: () -> Boolean): List<LiteratureIndex.Hit> {
        val packPins = pins()
        val local = loadCorpus(packPins, cancel)
        return queryCorpus(local, checkedCli(packPins), query, cancel).second
    }

    fun probeCorpus(cancel: () -> Boolean, progress: (String) -> Unit) {
        require(mode == GenerationMode.REHEARSAL)
        val packPins = pins()
        val local = loadCorpus(packPins, cancel)
        val cli = checkedCli(packPins)
        val probes = JSONArray()
        for (row in local.probeRows) {
            progress("문헌 색인 대조 · 행 $row")
            val (embedding, hits) = queryCorpus(local, cli, local.index.chunkAt(row).original, cancel)
            probes.put(JSONObject().put("row", row).put("embedding_f32le", Base64.encodeToString(embedding, Base64.NO_WRAP))
                .put("hits", hits.probeHits()))
        }
        if (cancel()) throw CancellationException()
        val dir = requireNotNull(context.getExternalFilesDir("report6-probe"))
        check(dir.isDirectory || dir.mkdirs())
        val receipt = AtomicFile(File(dir, "probes.json"))
        val stream = receipt.startWrite()
        try {
            stream.write(canonical(JSONObject().put("release_sha256", local.releaseSha)
                .put("measured_at", Instant.now().toString()).put("probes", probes)).toByteArray())
            receipt.finishWrite(stream)
        } catch (e: Exception) {
            receipt.failWrite(stream)
            throw e
        }
    }

    fun generate(bundle: ReportBundle, scopes: Set<String>, cancel: () -> Boolean, progress: (String) -> Unit): Result {
        if (!included()) return Result("모델 없음", null)
        val started = System.nanoTime()
        val pack = try {
            val pins = pins()
            val manifest = verifiedManifest(pins)
            unavailable(bundle, manifest)?.let { return it }
            load(pins, manifest, cancel, progress)
        } catch (e: CancellationException) { throw e }
        catch (_: Exception) {
            if (mode == GenerationMode.REHEARSAL) Log.i("NovaReport6", "report6 asset preparation failed")
            return Result("모델·지식표 파일 확인 필요", null)
        }
        require(scopes.all { id -> pack.rows.any { it.scopeId == id } })
        val id = UUID.randomUUID().toString()
        val request = JSONObject().put("schema_version", "nova508.llm.report6-call.v1").put("request_id", id)
            .put("mode", mode.wire).put("asset_manifest_sha256", pack.sha)
            .put("class_map_version", bundle.data.getString("class_map_version"))
            .put("detector_sha256", bundle.data.getString("model_sha"))
            .put("bundle_sha256", bundle.fingerprint).put("verified_scope_ids", JSONArray(scopes.sorted()))
        val observation = ReportLanguage.observe(bundle)
        val start = System.nanoTime()
        val prepareMs = (start - started)/1_000_000
        val gen = pack.manifest.getJSONObject("generation")
        val timings = JSONArray()
        var rawSha: String? = null
        var status = "failed"
        var attemptedGeneration = false
        var hits = emptyList<ReportLanguage.Entry>()
        fun block(answer: JSONObject) = answer.put("bundle_id", bundle.id)
            .put("generator", if (attemptedGeneration) gen else JSONObject.NULL)
            .put("retrieved", JSONArray(hits.map { it.citation() })).put("status", status)
            .put("generated_at", Instant.now().toString()).put("latency_ms", (System.nanoTime()-start)/1_000_000)
        val audit = File(root, "audit/${mode.wire}").apply { check(isDirectory || mkdirs()) }
        try {
            progress("확인 범위의 원인·조치 검색")
            if (!generationOnly(pack.manifest)) {
                hits = ReportLanguage.retrieve(observation, scopes, pack.rows, pack.vectors, pack.manifest.getDouble("min_cosine")) { query ->
                    decodeEmbedding(runModel(pack.cli, File(pack.dir, assetNames.getValue("embedding")),
                        "embed", query, cancel, timings))
                }
            }
            progress("폰 언어모델 생성")
            attemptedGeneration = true
            val raw = runModel(pack.cli, File(pack.dir, assetNames.getValue("generation")),
                "generate", ReportLanguage.prompt(pack.system, observation, hits), cancel, timings)
            rawSha = raw.sha256()
            val output = ReportLanguage.validate(raw, observation, hits)
            status = if (hits.isEmpty()) "no_kb_hit" else "ok"
            return Result(if (hits.isEmpty()) "검수 근거 없음" else "설명 완료", mode.forStorage(block(output)))
        } catch (e: CancellationException) { throw e }
        catch (_: PhoneMemoryLow) { status = "failed"; return Result("메모리 부족", null) }
        catch (e: OutOfMemoryError) { status = "failed"; throw e }
        catch (_: TimeoutException) { status = "failed"; return Result("폰 모델 시간 초과", null) }
        catch (_: Exception) {
            status = "failed"
            val empty = JSONObject().put("text_summary", "").put("text_rationale", "")
                .put("causes", JSONArray()).put("actions", JSONArray())
            return Result("설명 생성·검증 실패", mode.forStorage(block(empty)))
        } finally {
            val record = JSONObject().put("request", request).put("bundle_id", bundle.id).put("status", status)
                .put("first_raw_sha256", rawSha ?: JSONObject.NULL)
            if (mode == GenerationMode.REHEARSAL) {
                record.put("metrics", timings).put("elapsed_ms", (System.nanoTime()-start)/1_000_000)
                Log.i("NovaReport6", JSONObject().put("sft_run_id", gen.getString("sft_run_id"))
                    .put("status", status).put("prepare_ms", prepareMs)
                    .put("elapsed_ms", record.getLong("elapsed_ms")).put("metrics", timings).toString())
                record.put("prepare_ms", prepareMs)
            }
            File(audit, "$id.json").writeText(canonical(record))
        }
    }

    private fun decodeEmbedding(raw: ByteArray): FloatArray {
        require(raw.size == 4096)
        val buffer = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(1024) { buffer.float }
    }

    private fun runModel(cli: File, model: File, op: String, text: String, cancel: () -> Boolean,
                         timings: JSONArray? = null): ByteArray {
        if (cancel()) throw CancellationException()
        val embed = op == "embed"
        // stdout goes to a private file so the child's output pipe cannot block the cancellation thread.
        val input = File(context.cacheDir, "report6-prompt.tmp")
        val output = File(context.cacheDir, "report6-output.tmp")
        val stderr = File(context.cacheDir, "report6-metrics.tmp")
        val measure = mode == GenerationMode.REHEARSAL && timings != null
        val start = System.nanoTime()
        try {
            input.writeText(text)
            return PhoneModelProcess.invoke(output, if (embed) 30_000 else 90_000, if (embed) 4096 else 32768,
                cancel, ::memoryLow) {
                ProcessBuilder(cli.path, op, model.path, input.path).apply {
                    environment()["LD_LIBRARY_PATH"] = cli.parent
                    redirectOutput(output)
                    redirectError(if (measure) stderr else File("/dev/null"))
                }.start()
            }
        } finally {
            if (measure) {
                val timing = JSONObject().put("op", op).put("call_ms", (System.nanoTime() - start)/1_000_000)
                if (stderr.isFile && stderr.length() <= 1_048_576) {
                    runCatching { stderr.useLines { lines -> lines.lastOrNull { it.startsWith("NOVA508_REPORT6_METRICS ") } } }.getOrNull()
                        ?.split(' ')?.drop(1)?.mapNotNull(String::toLongOrNull)?.takeIf { it.size == 4 }?.let {
                            timing.put("native_rc", it[0]).put("native_ms", it[2])
                            if (it[1] >= 0) timing.put("ttft_ms", it[1])
                            if (it[3] >= 0) timing.put("child_peak_rss_kib", it[3])
                        }
                }
                timings.put(timing.put("app_end_pss_kib", Debug.getPss()))
            }
            input.delete()
            output.delete()
            stderr.delete()
        }
    }

    companion object {
        fun unavailable(bundle: ReportBundle, manifest: JSONObject): Result? = when {
            bundle.data.getString("model_sha") != manifest.getString("detector_sha256") ||
                bundle.data.getString("class_map_version") != manifest.getString("class_map_version") ->
                Result("검출 모델 지문 불일치", null)
            bundle.photos.isEmpty() -> Result("대표 사진 없음", null)
            else -> null
        }

        const val EMBEDDING = "08fbd4cc048be9b4acf284b4caded20d0fe8a9422106a11e102a18d55d58896f"
        val generationRoles = setOf("generation", "prompt", "model_license", "runtime_license")
        val assetNames = mapOf("generation" to "model-Q4_K_M.gguf", "embedding" to "embedding-Q4_K_M.gguf",
            "entries" to "entries.json", "vectors" to "vectors.f32", "prompt" to "PROMPT.json", "model_license" to "QWEN-LICENSE.txt",
            "embedding_license" to "EMBEDDING-LICENSE.txt", "runtime_license" to "LLAMACPP-LICENSE.txt")
    }
}

package org.nova508.ondevice.demo.report

import android.content.Context
import android.os.Handler
import android.os.Looper
import org.json.JSONObject
import org.nova508.ondevice.BuildConfig
import org.nova508.ondevice.demo.delivery.DeliveryRuntime
import org.nova508.ondevice.demo.delivery.LoopbackConnection
import org.nova508.ondevice.events.EventQueue
import java.io.File
import java.util.concurrent.CancellationException

internal data class ReportItem(val bundle: ReportBundle, val state: ReportState.Row) {
    val generation: String get() = if (state.generation == "미생성" && BuildConfig.REPORT6_PINS.isEmpty())
        "모델 없음" else state.generation
    val title: String get() {
        val p = bundle.data.getJSONObject("max_boxes_per_frame_by_class")
        val input = when {
            bundle.photoReplay -> "사진 1장 · "
            bundle.data.getString("capture_source") == ReportCapture.AIRBORNE.source -> "드론 탑재 · "
            bundle.data.getString("capture_source") == ReportCapture.CAMERA_IMPORT.source -> "일반 카메라 · "
            else -> ""
        }
        return "$input${bundle.data.getString("start_wall")} · 한 화면 최대 긁힘 ${p.getInt("302")}개, 박리 ${p.getInt("303")}개"
    }
    val detail: String get() {
        val d = bundle.data
        val total = d.getJSONObject("cumulative_detections_by_class")
        val status = when {
            state.receipt != null -> "USB 접수 · 보고서 ${state.receipt.getLong("report_id")}"
            state.manifest != null -> "USB 접수 확인 대기"
            else -> "USB 미접수"
        }
        if (bundle.photoReplay) return "대표 사진 ${bundle.photos.size}장 · $generation · $status"
        return "누적 관측 긁힘 ${total.getInt("302")}회 · 박리 ${total.getInt("303")}회(같은 결함 반복 관측 포함)\n" +
            "검출 프레임 ${d.getInt("detection_frames")}장 · 대표 사진 ${bundle.photos.size}장 · $generation · $status"
    }
}

internal class ReportJobs private constructor(private val context: Context) {
    private val main = Handler(Looper.getMainLooper())
    private val work = DeliveryRuntime.get(context)
    private val store by lazy { ReportState(context, model.mode).also { it.recover() } }
    private val model by lazy { PhoneExplanation(context) }
    val rehearsal: Boolean get() = model.mode == GenerationMode.REHEARSAL
    val modelId: String get() = model.profile.modelId
    val generatorRunId: String? get() = model.generatorRunId
    val hasCorpus: Boolean get() = BuildConfig.REPORT6_HAS_CORPUS
    val hasExplanationPack: Boolean get() = BuildConfig.REPORT6_PINS.isNotEmpty()
    fun displayBlock(item: ReportItem) = if (hasExplanationPack) model.mode.forDisplay(item.state.explanation) else null
    fun currentExplanation(item: ReportItem): Boolean {
        val block = displayBlock(item) ?: return false
        return block.optString("status") == "ok" && (rehearsal || model.profile.permitsUsb(model.mode, block))
    }
    fun canSend(item: ReportItem, includeIncomplete: Boolean): Boolean {
        if (rehearsal) return false
        item.state.manifest?.let { return ReportSubmission.validSource(item.bundle) && permitsFrozen(it) }
        val block = item.state.explanation.takeIf { hasExplanationPack }
        return ReportSubmission.ready(item.bundle, block, hasExplanationPack, includeIncomplete) &&
            model.profile.permitsUsb(model.mode, block)
    }

    private fun permitsFrozen(bytes: ByteArray): Boolean = runCatching {
        val frozen = JSONObject(String(bytes, Charsets.UTF_8))
        !frozen.has("rehearsal") && !frozen.has("transport_allowed") &&
            model.profile.permitsUsb(model.mode, frozen.optJSONObject("explanation"))
    }.getOrDefault(false)
    private val listeners = mutableSetOf<() -> Unit>()
    @Volatile var items = emptyList<ReportItem>(); private set
    @Volatile var notes = emptyList<String>(); private set
    @Volatile var checkedSessions = emptyMap<String, Long>(); private set
    @Volatile var message = ""; private set
    @Volatile var scopes = emptyMap<String, String>(); private set
    @Volatile var literature = emptyList<LiteratureIndex.Hit>(); private set
    @Volatile var busy = false; private set
    @Volatile private var cancelled = false
    var indexed = false; private set

    fun observe(listener: () -> Unit) { listeners.add(listener) }
    fun remove(listener: () -> Unit) { listeners.remove(listener) }
    private fun publish() { main.post { listeners.toList().forEach { it() } } }
    private fun progress(value: String) { message = value; publish() }
    private fun checkpoint() { if (cancelled) throw CancellationException() }
    fun cancel() { cancelled = true; progress("현재 작업을 마치는 중") }

    private fun launch(label: String, job: () -> Unit): Boolean {
        if (busy) return false
        cancelled = false
        busy = true
        message = label
        val ok = work.reportWork(done = { busy = false; publish() }) {
            try { job() }
            catch (_: CancellationException) { message = "중단됨 · 완료한 묶음은 저장했습니다" }
            catch (_: OutOfMemoryError) { message = "폰 메모리 부족 · 다시 시도하세요" }
            catch (e: Exception) { message = publicProblem(e) }
        }
        if (!ok) { busy = false; message = "촬영이나 전송을 마친 뒤 다시 시도하세요" }
        publish()
        return ok
    }
    fun scan() = launch("촬영 기록 확인 중") {
        val root = requireNotNull(context.getExternalFilesDir(null))
        val found = EventQueue(context).use { queue ->
            BundleCatalog(File(root, "sessions"), queue::visitSession).scan(::checkpoint, ::progress)
        }
        val issues = found.notes.toMutableList()
        items = found.bundles.mapNotNull { b ->
            try { ReportItem(b, store.row(b)) } catch (_: IllegalStateException) {
                issues += "${b.sid} · 원본 변경, 기존 접수 기록 대조 필요"; null
            }
        }
        scopes = try { model.scopes() } catch (_: Exception) { issues += "설명 모델 지식표 확인 필요"; emptyMap() }
        notes = issues
        checkedSessions = found.checkedSessions
        indexed = true
        message = "저장된 묶음 ${items.size}개"
    }

    fun searchLiterature(query: String) = launch("폰에서 문헌 검색 중") {
        literature = emptyList()
        publish()
        val hits = model.searchCorpus(query, ::isCancelled)
        checkpoint()
        literature = hits
        message = "문헌 검색 완료 · ${hits.size}개"
    }

    fun probeLiterature() = launch("문헌 색인 대조 중") {
        model.probeCorpus(::isCancelled, ::progress)
        message = "문헌 색인 대조 완료 · USB로 계측 파일을 읽을 수 있습니다"
    }

    private fun isCancelled() = cancelled

    fun generate(ids: Set<String>, verifiedScopes: Set<String>) = hasExplanationPack && launch("설명 준비 중") {
        val targets = items.filter { it.bundle.id in ids && it.state.manifest == null }
        for ((i, item) in targets.withIndex()) {
            checkpoint()
            val b = item.bundle
            progress("설명 만들기 ${i+1} / ${targets.size} · 모델 확인")
            if (currentExplanation(item)) continue
            store.generated(b, "생성 중", null)
            try {
                val result = model.generate(b, verifiedScopes, { cancelled }) { progress("설명 만들기 ${i+1} / ${targets.size} · $it") }
                checkpoint()
                store.generated(b, result.label, result.block)
            } catch (e: Exception) {
                store.generated(b, if (e is CancellationException) "중단됨" else "설명 생성 실패", null)
                if (e is CancellationException) throw e
            } catch (_: OutOfMemoryError) {
                store.generated(b, "메모리 부족", null)
            } finally { refreshItem(b) }
        }
        message = "설명 작업 종료 · 묶음별 결과를 확인하세요"
    }

    fun upload(ids: Set<String>, includeIncomplete: Boolean, settings: LoopbackConnection): Boolean {
        if (rehearsal) {
            settings.close()
            return false
        }
        val accepted = launch("USB 접수 확인 중") {
            settings.use {
                val root = requireNotNull(context.getExternalFilesDir(null))
                val targets = items.filter { it.bundle.id in ids && it.state.receipt == null }
                val temp = File(context.cacheDir, "report6-transfer").also { check(it.isDirectory || it.mkdirs()) }
                temp.listFiles().orEmpty().filter { it.name.startsWith("bundle-frame-") }.forEach { it.delete() }
                val upload = BundleUpload(UsbWire(settings), temp)
                EventQueue(context).use { queue ->
                    val catalog = BundleCatalog(File(root, "sessions"), queue::visitSession)
                    for ((i, item) in targets.withIndex()) {
                        checkpoint()
                        val b = item.bundle
                        progress("USB 전송 ${i+1} / ${targets.size}")
                        catalog.confirmSource(b)
                        val row = store.row(b)
                        require(canSend(ReportItem(b, row), includeIncomplete)) { "묶음 출처 또는 설명·사진 상태 확인 필요" }
                        val bytes = row.manifest ?: run {
                            ReportSubmission.encode(b, row.explanation, item.generation, hasExplanationPack)
                        }
                        require(permitsFrozen(bytes)) { "기존 묶음의 생성 모델 확인 필요" }
                        try {
                            val receipt = upload.send(b, bytes, { sha -> checkpoint(); catalog.photoFile(b.sid, sha) },
                                freeze = { store.freeze(b) { bytes } })
                            store.received(b, receipt)
                        } finally { refreshItem(b) }
                    }
                }
                message = "USB 접수 완료 · ${targets.size}개"
            }
        }
        if (!accepted) settings.close()
        return accepted
    }

    private fun refreshItem(b: ReportBundle) {
        val updated = ReportItem(b, store.row(b))
        items = items.map { if (it.bundle.id == b.id) updated else it }
        publish()
    }
    private fun publicProblem(e: Exception): String = when (e.message) {
        "USB 수집 토큰·승인 확인 필요", "서버 접수 내용 충돌 · 기존 보고서 보존", "대표 사진 누락 또는 변경",
        "현재 운영 모델로 다시 생성하세요", "기존 묶음의 생성 모델 확인 필요", "대표 사진 지문 불일치",
        "원본 촬영 세션 확인 필요", "일반 카메라 영상 처리 미완료", "묶음 ID 또는 접수 지문 불일치",
        "묶음 출처 또는 설명·사진 상태 확인 필요", "일반 카메라 원본 정보가 바뀌었습니다" -> e.message!!
        else -> "작업을 완료하지 못했습니다. USB 연결과 촬영 기록을 확인한 뒤 재개하세요."
    }

    companion object {
        @Volatile private var instance: ReportJobs? = null
        fun get(context: Context): ReportJobs = instance ?: synchronized(this) {
            instance ?: ReportJobs(context.applicationContext).also { instance = it }
        }
    }
}

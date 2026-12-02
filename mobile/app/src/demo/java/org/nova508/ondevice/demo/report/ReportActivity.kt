package org.nova508.ondevice.demo.report

import android.app.Activity
import android.app.AlertDialog
import android.os.Bundle
import android.text.InputType
import android.view.View
import android.view.WindowManager
import android.widget.*
import org.nova508.ondevice.demo.DemoPalette
import org.nova508.ondevice.demo.DemoUi
import org.nova508.ondevice.demo.delivery.LoopbackConnection
import org.nova508.ondevice.s1.android.WindowContent

class ReportActivity : Activity() {
    private val jobs by lazy { ReportJobs.get(this) }
    private val ui by lazy { DemoUi(this) }
    private val selected = mutableSetOf<String>()
    private val observer: () -> Unit = { render() }
    private var displayed: List<ReportItem>? = null
    private lateinit var rows: LinearLayout
    private lateinit var status: TextView
    private lateinit var issues: TextView
    private lateinit var sessionCheck: TextView
    private lateinit var refresh: Button
    private lateinit var all: Button
    private lateinit var generate: Button
    private lateinit var send: Button
    private lateinit var cancel: Button
    private lateinit var incomplete: CheckBox
    private var literatureSearch: Button? = null
    private var literatureProbe: Button? = null
    private var literatureResults: TextView? = null
    private var displayedLiterature: List<LiteratureIndex.Hit>? = null
    private var credentialDialog: AlertDialog? = null

    private fun column() = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
    private fun label(value: String, size: Float = 15f) = ui.text(value, size, DemoPalette.INK)
    private fun button(parent: LinearLayout, name: String, click: () -> Unit) =
        ui.outlined(name).also { b ->
            parent.addView(b, -1, ui.dp(48f))
            b.setOnClickListener { click() }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        selected.addAll(savedInstanceState?.getStringArrayList("selected").orEmpty())
        val page = column().apply {
            val p = ui.dp(14f)
            setPadding(p, p, p, p)
            setBackgroundColor(DemoPalette.WHITE)
        }
        page.addView(ui.text("저장된 촬영 묶음", 23f, DemoPalette.INK, true))
        if (org.nova508.ondevice.BuildConfig.REPORT6_PINS.isNotEmpty()) {
            val run = jobs.generatorRunId ?: "모델 자산 확인 필요"
            page.addView(label(if (jobs.rehearsal) {
                "내부 리허설 · ${jobs.modelId}\n$run\n연결·속도 점검용 · USB 전송 차단"
            } else "폰 설명 모델 · ${jobs.modelId}\n$run"))
        } else page.addView(label("설명 팩 없음 · 사진과 검출 결과는 USB로 보낼 수 있습니다"))
        status = label("").also { page.addView(it) }
        val scroll = ScrollView(this)
        page.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        val list = column().also { scroll.addView(it) }
        refresh = button(list, "촬영 기록 다시 읽기") { jobs.scan() }
        all = button(list, "전체 선택") {
            if (selected.size == jobs.items.size) selected.clear() else selected.addAll(jobs.items.map { it.bundle.id })
            displayed = null
            render()
        }
        rows = column().also { list.addView(it) }
        sessionCheck = label("", 13f).also { list.addView(it) }
        issues = label("", 13f).also { list.addView(it) }
        if (jobs.hasCorpus) {
            literatureSearch = button(list, "문헌 검색") { searchLiterature() }
            if (jobs.rehearsal) literatureProbe = button(list, "문헌 색인 대조 · 3행") { jobs.probeLiterature() }
            literatureResults = label("", 14f).also { list.addView(it) }
        }
        incomplete = CheckBox(this).apply {
            text = if (jobs.hasExplanationPack) "설명·사진이 미완료인 묶음도 전송" else "대표 사진이 없는 묶음도 전송"
            setTextColor(DemoPalette.INK)
            setOnCheckedChangeListener { _, _ -> renderControls() }
        }
        page.addView(incomplete)
        generate = button(page, "설명 만들기") { confirmGeneration() }
        send = button(page, "선택 묶음 USB 전송") { confirmUpload() }
        cancel = button(page, "작업 중단") { jobs.cancel() }
        button(page, "촬영 화면으로") { finish() }
        WindowContent.install(this, page)
        if (!jobs.busy && (savedInstanceState == null || !jobs.indexed)) jobs.scan()
    }

    override fun onStart() { super.onStart(); jobs.observe(observer); render() }
    override fun onStop() { credentialDialog?.dismiss(); jobs.remove(observer); super.onStop() }
    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putStringArrayList("selected", ArrayList(selected))
    }

    private fun render() {
        status.text = jobs.message
        val items = jobs.items
        if (jobs.indexed) selected.retainAll(items.map { it.bundle.id }.toSet())
        if (displayed !== items) {
            displayed = items
            rows.removeAllViews()
            items.forEach { item ->
                val check = CheckBox(this).apply {
                    text = item.title
                    setTextColor(DemoPalette.INK)
                    isChecked = item.bundle.id in selected
                    setOnCheckedChangeListener { _, checked ->
                        if (checked) selected.add(item.bundle.id) else selected.remove(item.bundle.id)
                        renderControls()
                    }
                }
                rows.addView(check)
                rows.addView(label(item.detail, 14f))
                button(rows, "묶음 상세 보기") { detail(item) }
            }
        }
        issues.text = jobs.notes.joinToString("\n")
        sessionCheck.text = jobs.checkedSessions.entries.joinToString("\n") { (id, count) -> "$id · 큐 사건 ${count}건" }
        val literature = jobs.literature
        if (displayedLiterature !== literature) {
            displayedLiterature = literature
            literatureResults?.text = literature.joinToString("\n\n") { hit ->
                val chunk = hit.chunk
                val section = chunk.section?.let { " · $it" }.orEmpty()
                "미검수 · ${chunk.document} · PDF ${chunk.pdfPage}쪽$section\n${chunk.original}"
            }
        }
        renderControls()
    }

    private fun uploadable() = jobs.items.filter {
        it.bundle.id in selected && it.state.receipt == null && jobs.canSend(it, incomplete.isChecked)
    }

    private fun renderControls() {
        if (!::cancel.isInitialized) return
        val idle = !jobs.busy
        refresh.isEnabled = idle
        literatureSearch?.isEnabled = idle
        literatureProbe?.isEnabled = idle
        all.isEnabled = jobs.items.isNotEmpty()
        all.text = if (all.isEnabled && selected.size == jobs.items.size) "전체 선택 해제" else "전체 선택"
        generate.visibility = if (jobs.hasExplanationPack) View.VISIBLE else View.GONE
        generate.isEnabled = jobs.hasExplanationPack && idle &&
            jobs.items.any { it.bundle.id in selected && it.state.manifest == null && !jobs.currentExplanation(it) }
        send.isEnabled = idle && uploadable().isNotEmpty()
        incomplete.visibility = if (jobs.rehearsal) View.GONE else View.VISIBLE
        send.visibility = if (jobs.rehearsal) View.GONE else View.VISIBLE
        incomplete.isEnabled = idle
        cancel.visibility = if (idle) View.GONE else View.VISIBLE
    }

    private fun detail(item: ReportItem) {
        val block = jobs.displayBlock(item)
        val sourceType = item.bundle.data.getString("capture_source")
        val imported = sourceType == ReportCapture.CAMERA_IMPORT.source
        val message = buildString {
            appendLine(item.bundle.sid)
            if (imported) appendLine("폰에서 영상을 다시 분석한 시각")
            appendLine("${item.bundle.data.getString("start_wall")} ~ ${item.bundle.data.getString("end_wall")}")
            if (java.time.OffsetDateTime.parse(item.bundle.data.getString("end_wall")).toInstant() <
                java.time.OffsetDateTime.parse(item.bundle.data.getString("start_wall")).toInstant()) appendLine("촬영 중 폰 시계가 바뀌었습니다.")
            appendLine(item.detail)
            if (sourceType == ReportCapture.AIRBORNE.source) {
                appendLine("드론 탑재 · 드론에 단 폰으로 촬영 · 폰 안에서 검출")
            }
            if (imported) {
                val source = item.bundle.data.getJSONObject("replay_source")
                val kind = if (item.bundle.photoReplay) "사진" else "영상"
                appendLine("폰 기본 카메라로 찍은 ${kind}을 폰 앱에서 다시 분석")
                appendLine(source.getString("original_path").substringAfterLast('/'))
                appendLine(if (source.isNull("captured_at")) "촬영 시각 기록 없음" else "촬영 시각 ${source.getString("captured_at")}")
                if (item.bundle.photoReplay && item.bundle.photos.isEmpty()) appendLine("대표 사진이 없어 USB로 보낼 수 없습니다.")
            }
            val quality = item.bundle.data.getJSONObject("quality")
            appendLine("종료 ${quality.getString("end_reason")}")
            if (!item.bundle.photoReplay) appendLine("보류와 검출이 겹친 프레임 ${quality.getInt("held_detection_frames")}장")
            appendLine("사진 누락 ${quality.getInt("missing_photos")}장 · 손상 ${quality.getInt("invalid_photos")}장")
            if (block != null) {
                block.optJSONObject("generator")?.let {
                    appendLine("생성 모델 · ${it.getString("model_id")}")
                    appendLine(it.getString("sft_run_id"))
                }
                appendLine(block.getString("text_summary"))
                appendLine(block.getString("text_rationale"))
                for ((key, title) in listOf("causes" to "원인 후보", "actions" to "조치 후보")) {
                    for (row in block.getJSONArray(key).objects()) appendLine("$title · ${row.getString("text")} [${row.getString("entry_id")}]")
                }
                for (ref in block.getJSONArray("retrieved").objects()) {
                    appendLine("[${ref.getString("entry_id")}] ${ref.getString("doc_id")} · ${ref.getString("page")}쪽")
                }
            }
        }
        AlertDialog.Builder(this).setTitle("촬영 묶음 상세").setMessage(message.trim())
            .setPositiveButton("닫기", null).show()
    }

    private fun confirmGeneration() {
        val ids = selected.toSet()
        val scopes = jobs.scopes.toSortedMap().entries.toList()
        if (scopes.isEmpty()) { jobs.generate(ids, emptySet()); return }
        val verified = mutableSetOf<String>()
        AlertDialog.Builder(this).setTitle("선택한 묶음 모두에서 확인한 적용 조건")
            .setMultiChoiceItems(scopes.map { it.value }.toTypedArray(), BooleanArray(scopes.size)) { _, i, on ->
                if (on) verified.add(scopes[i].key) else verified.remove(scopes[i].key)
            }.setNegativeButton("취소", null).setPositiveButton("설명 만들기") { _, _ ->
                jobs.generate(ids, verified.toSet())
            }.show()
    }

    private fun searchLiterature() {
        val query = EditText(this).apply {
            hint = "문헌에 물어볼 내용"
            isSaveEnabled = false
        }
        val dialog = AlertDialog.Builder(this).setTitle("문헌 검색").setView(query)
            .setNegativeButton("취소", null).setPositiveButton("검색", null).create()
        dialog.window?.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val text = query.text.toString().trim()
            if (text.isNotEmpty() && text.toByteArray().size <= 480) {
                jobs.searchLiterature(text)
                dialog.dismiss()
            } else {
                query.error = "질문을 480바이트 이내로 입력하세요"
            }
        }
    }

    private fun confirmUpload() {
        val targets = uploadable()
        if (targets.isEmpty()) return
        val include = incomplete.isChecked
        val ids = targets.map { it.bundle.id }.toSet()
        val photos = targets.flatMap { it.bundle.photos }
        val form = column().apply { setPadding(ui.dp(18f), 0, ui.dp(18f), 0) }
        val status = when {
            !jobs.hasExplanationPack -> "설명 없음 사유를 함께 접수합니다."
            include -> "설명·사진 미완료 자료도 접수합니다."
            else -> "설명과 사진이 준비된 자료만 접수합니다."
        }
        form.addView(label("묶음 ${ids.size}개 · 대표 사진 ${photos.size}장 · ${photos.sumOf { it.getLong("bytes") }}바이트\n" +
            "USB로 연결한 Mac에 접수합니다.\n$status"))
        val port = EditText(this).apply { hint = "USB 포트"; inputType = InputType.TYPE_CLASS_NUMBER; setText("8000") }
        val token = EditText(this).apply {
            hint = "수집 토큰"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            isSingleLine = true
            isSaveEnabled = false
            importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO
        }
        form.addView(port); form.addView(token)
        val dialog = AlertDialog.Builder(this).setTitle("USB 전송 확인").setView(form)
            .setNegativeButton("취소", null).setPositiveButton("전송", null).create()
        credentialDialog = dialog
        dialog.setOnDismissListener { token.text.clear(); credentialDialog = null }
        dialog.show()
        dialog.window?.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val secret = CharArray(token.length()) { i -> token.text[i] }
            val settings = try { LoopbackConnection(port.text.toString().toInt(), secret) }
            catch (_: IllegalArgumentException) { token.error = "포트와 수집 토큰을 확인하세요"; return@setOnClickListener }
            finally { secret.fill('\u0000') }
            dialog.dismiss()
            jobs.upload(ids, include, settings)
        }
    }
}

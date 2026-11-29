package org.nova508.ondevice.demo

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.SystemClock
import android.text.InputType
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.method.PasswordTransformationMethod
import android.text.style.AbsoluteSizeSpan
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.view.Choreographer
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.AbsListView
import android.widget.BaseAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ListView
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.core.content.ContextCompat
import org.nova508.ondevice.demo.delivery.*
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.input.CameraSource
import org.nova508.ondevice.input.FrameSource
import org.nova508.ondevice.input.ImageFolderSource
import org.nova508.ondevice.model.ModelSidecar
import org.nova508.ondevice.s1.android.WindowContent
import org.nova508.ondevice.session.SessionConfig
import org.nova508.ondevice.session.SessionRunner
import org.nova508.ondevice.session.UiSink
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * 시연 화면. 가운데에 카메라(또는 합성 그림)와 검출 상자를 크게 두고, 아래에 시작/정지 하나와 선택 몇 개만 둔다.
 * 사건 전송과 모델 정보는 위로 올라오는 판에 있다. 세션은 두 가지다: 직접 촬영(폰 카메라 + `models/flight` 의
 * 실제 모델) 또는 고정 합성 3장(대역 모델). 전송은 추론이 끝난 세션에서 고른 한 건을 버튼으로만 시작한다.
 */
class DemoActivity : ComponentActivity(), UiSink {
    private lateinit var ui: DemoUi
    private lateinit var stage: DemoStageView
    private lateinit var primary: Button
    private lateinit var cameraTab: RadioButton
    private lateinit var synthTab: RadioButton
    private lateinit var gpuBox: CheckBox
    private lateinit var airBox: CheckBox
    private lateinit var overlayBox: CheckBox
    private lateinit var optionRow: View
    private lateinit var synthNote: View
    private lateinit var summaryView: TextView
    private lateinit var openSendButton: Button
    private lateinit var sendButton: Button
    private lateinit var refreshButton: Button
    private lateinit var portInput: EditText
    private lateinit var tokenInput: EditText
    private lateinit var eventList: ListView
    private lateinit var eventHeading: TextView
    private lateinit var deliveryView: TextView
    private lateinit var modelView: TextView
    private lateinit var scrim: View
    private lateinit var sendSheet: View
    private lateinit var infoSheet: View
    private val events = EventAdapter()
    private val fps = FpsMeter()
    private val closeOnBack = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() { closeSheets() }
    }
    private var runtime: DeliveryRuntime? = null
    private var choices = emptyList<DemoEventChoice>()
    private var selected: String? = null
    private var selectedRecord: DeliveryRecord? = null
    private var recordLoaded = false
    private var revision = 0
    private var modelRevision = 0
    private var cameraMode = true
    /** 가운데 영역이 시작 전 안내(대기 · 시작 불가)를 보이는 중이다. 결과가 떠 있을 때는 안내로 덮지 않는다. */
    private var stageIdle = true
    private var sessionStartMs: Long? = null
    @Volatile private var runner: SessionRunner? = null
    @Volatile private var destroyed = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = DemoUi(this)
        stage = DemoStageView(this)
        val root = FrameLayout(this).apply {
            setBackgroundColor(DemoPalette.WHITE)
            addView(LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                addView(topBar(), LinearLayout.LayoutParams(MATCH, ui.dp(52f)))
                addView(ui.hairline(), LinearLayout.LayoutParams(MATCH, ui.dp(1f)))
                addView(stage, LinearLayout.LayoutParams(MATCH, 0, 1f))
                addView(deck(), LinearLayout.LayoutParams(MATCH, WRAP))
            }, FrameLayout.LayoutParams(MATCH, MATCH))
        }
        scrim = View(this).apply {
            setBackgroundColor((DemoPalette.INK and 0x00FFFFFF) or 0x73000000)
            visibility = View.GONE
            setOnClickListener { closeSheets() }
        }
        root.addView(scrim, FrameLayout.LayoutParams(MATCH, MATCH))
        sendSheet = sheet("사건 전송", sendBody(), refreshButton)
        infoSheet = sheet("모델과 범위", infoBody(), null)
        for (panel in listOf(sendSheet, infoSheet)) {
            root.addView(panel, FrameLayout.LayoutParams(MATCH, WRAP, Gravity.BOTTOM).apply { topMargin = ui.dp(56f) })
        }
        WindowContent.install(this, root)
        // 3버튼 내비게이션 뒤에 깔리는 반투명 띠를 끈다(바탕색이 그대로 이어지게).
        window.isNavigationBarContrastEnforced = false
        onBackPressedDispatcher.addCallback(this, closeOnBack)
        runtime = try { DeliveryRuntime.get(applicationContext) } catch (_: Exception) { null }
        if (runtime == null) deliveryView.text = DeliveryView.reason(DeliveryReason.STORAGE)
        showIdle()
        updateButtons()
    }

    private fun topBar(): View {
        cameraTab = ui.tab("카메라").apply { id = View.generateViewId(); isChecked = true; typeface = Typeface.DEFAULT_BOLD }
        synthTab = ui.tab("합성").apply { id = View.generateViewId() }
        val tabs = RadioGroup(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(cameraTab, RadioGroup.LayoutParams(WRAP, MATCH))
            addView(synthTab, RadioGroup.LayoutParams(WRAP, MATCH))
            setOnCheckedChangeListener { _, id -> selectMode(id == cameraTab.id) }
        }
        return LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(ui.dp(16f), 0, ui.dp(4f), 0)
            addView(ui.text("SHIELD", 18f, DemoPalette.INK, bold = true).apply { letterSpacing = 0.12f })
            addView(ui.text("도장 검사", 13f, DemoPalette.GREY),
                LinearLayout.LayoutParams(0, WRAP, 1f).apply { leftMargin = ui.dp(8f) })
            addView(tabs, LinearLayout.LayoutParams(WRAP, MATCH))
            // 입력 고르기와 헷갈리지 않게 테두리 단추로 둔다.
            addView(ui.outlined("정보", small = true).apply { setOnClickListener { openSheet(infoSheet) } },
                LinearLayout.LayoutParams(WRAP, ui.dp(32f)).apply { leftMargin = ui.dp(10f); rightMargin = ui.dp(12f) })
        }
    }

    private fun deck(): View {
        gpuBox = ui.chip("GPU", true)
        airBox = ui.chip("드론 탑재", false)
        overlayBox = ui.chip("상자 표시", true)
        optionRow = LinearLayout(this).apply {
            addView(gpuBox, LinearLayout.LayoutParams(WRAP, MATCH))
            addView(airBox, LinearLayout.LayoutParams(WRAP, MATCH).apply { leftMargin = ui.dp(8f) })
            addView(overlayBox, LinearLayout.LayoutParams(WRAP, MATCH).apply { leftMargin = ui.dp(8f) })
        }
        synthNote = ui.text("고정 합성 그림 3장을 대역 모델로 추론합니다", 13f, DemoPalette.GREY).apply {
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
        }
        primary = ui.primary("촬영 시작").apply { setOnClickListener { onPrimary() } }
        summaryView = ui.text("", 14f, DemoPalette.GREY)
        openSendButton = ui.outlined("전송").apply { setOnClickListener { openSheet(sendSheet) } }
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(ui.dp(16f), ui.dp(12f), ui.dp(16f), ui.dp(12f))
            // 선택 줄과 합성 안내는 같은 자리를 쓴다. 입력을 바꿔도 시작 단추의 위치가 움직이지 않는다.
            addView(FrameLayout(context).apply {
                addView(optionRow, FrameLayout.LayoutParams(WRAP, MATCH))
                addView(synthNote, FrameLayout.LayoutParams(MATCH, MATCH))
            }, LinearLayout.LayoutParams(MATCH, ui.dp(40f)))
            addView(primary, LinearLayout.LayoutParams(MATCH, ui.dp(54f)).apply { topMargin = ui.dp(12f) })
            addView(LinearLayout(context).apply {
                gravity = Gravity.CENTER_VERTICAL
                addView(summaryView, LinearLayout.LayoutParams(0, WRAP, 1f))
                addView(openSendButton, LinearLayout.LayoutParams(WRAP, ui.dp(40f)))
            }, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(12f) })
        }
    }

    private fun sendBody(): View {
        refreshButton = ui.quiet("새로고침").apply { setOnClickListener { refresh() } }
        eventHeading = ui.text("", 14f, DemoPalette.GREY)
        eventList = ListView(this).apply {
            adapter = events
            choiceMode = ListView.CHOICE_MODE_SINGLE
            divider = ColorDrawable(DemoPalette.LINE)
            dividerHeight = ui.dp(1f)
            selector = ColorDrawable(0)
            isSaveEnabled = false
            // 판 전체가 스크롤되므로 목록을 만지는 동안에는 목록이 스크롤을 가져간다.
            isNestedScrollingEnabled = true
            setOnTouchListener { view, _ -> view.parent.requestDisallowInterceptTouchEvent(true); false }
            setOnItemClickListener { _, _, position, _ ->
                selected = choices.getOrNull(position)?.id
                loadSelected()
            }
        }
        portInput = ui.field(EditText(this), "포트 (1–65535)").apply {
            inputType = InputType.TYPE_CLASS_NUMBER; setText("8000")
            isSingleLine = true; isSaveEnabled = false
        }
        tokenInput = ui.field(EditText(this), "토큰 · 저장하지 않음").apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            isSingleLine = true
            // isSingleLine 이 변환기를 한 줄용으로 바꿔 가림이 풀린다(11-27 실폰 확인) — 가림을 다시 건다.
            transformationMethod = PasswordTransformationMethod.getInstance()
            isSaveEnabled = false
            setSaveFromParentEnabled(false)
            importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS
            importantForContentCapture = View.IMPORTANT_FOR_CONTENT_CAPTURE_NO_EXCLUDE_DESCENDANTS
            imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING or EditorInfo.IME_FLAG_NO_EXTRACT_UI
        }
        sendButton = ui.primary("선택한 사건 1건 전송").apply { isEnabled = false; setOnClickListener { sendSelected() } }
        deliveryView = ui.text("", 13f, DemoPalette.INK).apply {
            setTextIsSelectable(true)
            setLineSpacing(ui.dp(3f).toFloat(), 1f)
        }
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(eventHeading)
            addView(ui.hairline(), LinearLayout.LayoutParams(MATCH, ui.dp(1f)).apply { topMargin = ui.dp(10f) })
            addView(eventList, LinearLayout.LayoutParams(MATCH, ui.dp(188f)))
            addView(ui.hairline(), LinearLayout.LayoutParams(MATCH, ui.dp(1f)))
            addView(ui.text("받는 곳은 이 기기의 127.0.0.1 로 고정입니다", 13f, DemoPalette.GREY),
                LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(14f) })
            addView(LinearLayout(context).apply {
                addView(portInput, LinearLayout.LayoutParams(ui.dp(132f), WRAP))
                addView(tokenInput, LinearLayout.LayoutParams(0, WRAP, 1f).apply { leftMargin = ui.dp(8f) })
            }, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(8f) })
            addView(sendButton, LinearLayout.LayoutParams(MATCH, ui.dp(52f)).apply { topMargin = ui.dp(12f) })
            addView(deliveryView, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(12f) })
            addView(ui.text("한 번에 한 건만 보내고, 자동으로 다시 보내지 않습니다", 12f, DemoPalette.GREY),
                LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(10f) })
        }
    }

    private fun infoBody(): View {
        modelView = ui.text(NO_MODEL_YET, 14f, DemoPalette.INK).apply {
            setTextIsSelectable(true)
            setLineSpacing(ui.dp(4f).toFloat(), 1f)
        }
        val notes = listOf(
            "직접 촬영에는 정답 표시가 없습니다. 화면의 검출은 처리 흐름을 보이는 것이며 정확도 평가가 아닙니다.",
            "합성 입력은 랜덤 초기화 대역 모델로 연결만 점검합니다.",
            "전송은 이 기기의 127.0.0.1 로만 가고, 고른 사건 한 건의 본문만 보냅니다. 사진은 보내지 않습니다.",
            "이 빌드는 측정 판정(S1)과 별개입니다. 화면의 fps 와 경과 시간은 보기용 근삿값입니다.",
        )
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(modelView)
            addView(ui.hairline(), LinearLayout.LayoutParams(MATCH, ui.dp(1f)).apply { topMargin = ui.dp(14f) })
            for (note in notes) {
                addView(ui.text(note, 13f, DemoPalette.GREY).apply { setLineSpacing(ui.dp(3f).toFloat(), 1f) },
                    LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(12f) })
            }
        }
    }

    /** 아래에서 올라오는 판. 내용이 길거나 키보드가 올라오면 판 안에서 스크롤된다. */
    private fun sheet(title: String, body: View, action: View?): View {
        val head = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            addView(ui.text(title, 18f, DemoPalette.INK, bold = true), LinearLayout.LayoutParams(0, WRAP, 1f))
            action?.let { addView(it) }
            addView(ui.quiet("닫기").apply { setOnClickListener { closeSheets() } })
        }
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(ui.dp(20f), ui.dp(10f), ui.dp(20f), ui.dp(20f))
            addView(head, LinearLayout.LayoutParams(MATCH, WRAP).apply { rightMargin = -ui.dp(12f) })
            addView(body, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(6f) })
        }
        return ScrollView(this).apply {
            val r = ui.dp(14f).toFloat()
            background = GradientDrawable().apply {
                setColor(DemoPalette.WHITE)
                cornerRadii = floatArrayOf(r, r, r, r, 0f, 0f, 0f, 0f)
            }
            isClickable = true
            visibility = View.GONE
            addView(panel, FrameLayout.LayoutParams(MATCH, WRAP))
        }
    }

    private fun openSheet(target: View) {
        if (destroyed) return
        sendSheet.visibility = View.GONE
        infoSheet.visibility = View.GONE
        scrim.visibility = View.VISIBLE
        target.visibility = View.VISIBLE
        target.translationY = ui.dp(36f).toFloat()
        target.alpha = 0f
        target.animate().translationY(0f).alpha(1f).setDuration(160).start()
        closeOnBack.isEnabled = true
    }

    private fun closeSheets() {
        if (scrim.visibility != View.VISIBLE) return
        tokenInput.text.clear()
        (getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager).hideSoftInputFromWindow(scrim.windowToken, 0)
        scrim.visibility = View.GONE
        sendSheet.visibility = View.GONE
        infoSheet.visibility = View.GONE
        closeOnBack.isEnabled = false
    }

    override fun onResume() {
        super.onResume()
        refresh()
        if (stageIdle && cameraMode) checkModel()
    }

    private fun idle(): Boolean = runtime?.let { !it.busy && !it.sessionBusy } == true

    private fun selectMode(camera: Boolean) {
        if (cameraMode == camera) return
        cameraMode = camera
        cameraTab.typeface = if (camera) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        synthTab.typeface = if (camera) Typeface.DEFAULT else Typeface.DEFAULT_BOLD
        showIdle()
        updateButtons()
    }

    private fun showIdle() {
        stageIdle = true
        sessionStartMs = null
        stage.clearFrame()
        stage.clock(null, null)
        stage.readouts(false)
        if (cameraMode) {
            stage.setText(DemoStageView.Text("대기", title = "모델 확인 중", notice = DemoFlight.BADGE))
            checkModel()
        } else {
            ++modelRevision
            modelView.text = NO_MODEL_YET
            stage.setText(DemoStageView.Text("대기", title = "합성 그림 3장으로 연결을 점검합니다",
                detail = "시작하면 대역 모델로 추론합니다", notice = DemoBundle.BADGE))
        }
    }

    /** 시작 전에 모델 한 벌이 제자리에 있는지 읽어 본다. 시작할 때는 이 결과를 믿지 않고 다시 확인한다. */
    private fun checkModel() {
        val rt = runtime ?: return
        if (rt.sessionBusy) return
        val version = ++modelRevision
        rt.io.execute {
            val picked = try { getExternalFilesDir(null)?.let(DemoFlight::pick) } catch (_: Exception) { null }
            runOnUiThread {
                if (destroyed || version != modelRevision || rt.sessionBusy || !stageIdle || !cameraMode) return@runOnUiThread
                when (picked) {
                    is DemoFlight.Ready -> {
                        modelView.text = modelText(picked.sidecar, picked.sidecar.classMapVersion)
                        stage.setText(DemoStageView.Text("대기", title = "촬영 준비됨",
                            detail = "시작하면 카메라가 켜집니다", notice = DemoFlight.BADGE))
                    }
                    is DemoFlight.Unavailable -> blocked("촬영할 수 없습니다", picked.reason)
                    null -> blocked("촬영할 수 없습니다", "앱 저장소를 읽지 못했습니다.")
                }
            }
        }
    }

    private fun blocked(title: String, detail: String) {
        stageIdle = true
        stage.clearFrame()
        stage.clock(null, null)
        stage.readouts(false)
        stage.setText(DemoStageView.Text("시작 불가", title = title, detail = detail,
            notice = if (cameraMode) DemoFlight.BADGE else DemoBundle.BADGE))
    }

    private fun modelText(side: ModelSidecar, map: String) =
        "모델  ${side.modelId}\n버전  ${side.modelVersion}\n파일 해시  ${side.artifactSha256.take(12)}\n분류표  $map"

    private fun updateButtons() {
        val rt = runtime
        val running = rt?.sessionBusy == true
        val idle = rt != null && !rt.busy && !running
        primary.isEnabled = rt != null && (running || !rt.busy)
        primary.text = if (running) "정지" else if (cameraMode) "촬영 시작" else "합성 3장 추론"
        ui.paint(primary, if (running) DemoPalette.INK else DemoPalette.ACCENT)
        cameraTab.isEnabled = idle
        synthTab.isEnabled = idle
        optionRow.visibility = if (cameraMode) View.VISIBLE else View.INVISIBLE
        synthNote.visibility = if (cameraMode) View.GONE else View.VISIBLE
        for (box in listOf(gpuBox, airBox, overlayBox)) {
            box.isEnabled = idle
            box.alpha = if (idle) 1f else 0.45f
        }
        openSendButton.isEnabled = rt != null && !running
        // 이전 Activity의 추론 종료 직후에도 새 화면에서 직접 상태를 다시 읽을 수 있다.
        refreshButton.isEnabled = rt != null
        eventList.isEnabled = idle
        portInput.isEnabled = idle
        tokenInput.isEnabled = idle
        sendButton.isEnabled = idle && selected != null && recordLoaded && DeliveryView.canSend(selectedRecord)
        sendButton.text = if (selectedRecord == null) "선택한 사건 1건 전송" else "선택한 사건 1건 수동 재시도"
    }

    private fun summary(s: DemoSessionSummary): CharSequence {
        if (s.events == 0) return "사건 없음"
        val out = SpannableStringBuilder()
        for ((label, n) in listOf("사건" to s.events, "검출" to s.detections, "보류" to s.held)) {
            if (out.isNotEmpty()) out.append("    ")
            out.append(label).append(" ")
            val from = out.length
            out.append(DemoFormat.count(n.toLong()))
            out.setSpan(ForegroundColorSpan(DemoPalette.INK), from, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            out.setSpan(StyleSpan(Typeface.BOLD), from, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            out.setSpan(AbsoluteSizeSpan(17, true), from, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        return out
    }

    private fun refresh(session: String? = null) {
        val rt = runtime ?: return
        if (rt.sessionBusy) { updateButtons(); return }
        val version = ++revision
        recordLoaded = false
        updateButtons()
        rt.io.execute {
            val snapshot = try { rt.snapshot(session) } catch (_: Exception) { null }
            runOnUiThread {
                if (destroyed || version != revision || rt.sessionBusy) return@runOnUiThread
                choices = snapshot?.events ?: emptyList()
                selected = null
                selectedRecord = null
                summaryView.text = snapshot?.summary?.let(::summary) ?: "세션 목록을 읽지 못했습니다."
                events.set(choices)
                eventList.clearChoices()
                eventHeading.text = if (snapshot == null) "세션 목록을 읽지 못했습니다."
                    else DemoEventLabel.heading(choices.size, choices.any { it.ownCapture })
                deliveryView.text = "사건 선택 후 전송할 수 있습니다.\n보고서 준비: 미확인 · 알림: 미확인"
                updateButtons()
            }
        }
    }

    private fun loadSelected() {
        val version = ++revision
        selectedRecord = null
        recordLoaded = false
        updateButtons()
        val id = selected ?: run {
            deliveryView.text = "사건을 선택하세요.\n보고서 준비: 미확인 · 알림: 미확인"
            return
        }
        val rt = runtime ?: return
        deliveryView.text = "$id\n전달 상태 확인 중"
        rt.io.execute {
            var failed = false
            val row = try { rt.record(id) } catch (_: Exception) { failed = true; null }
            runOnUiThread {
                if (destroyed || version != revision || selected != id) return@runOnUiThread
                selectedRecord = row
                recordLoaded = !failed
                deliveryView.text = "$id\n" + if (failed) DeliveryView.reason(DeliveryReason.STORAGE) else DeliveryView.render(row)
                updateButtons()
            }
        }
    }

    private fun sendSelected() {
        val rt = runtime ?: return
        val id = selected ?: return
        if (!sendButton.isEnabled || !recordLoaded || rt.sessionBusy || rt.busy) return
        val chars = CharArray(tokenInput.length()) { tokenInput.text[it] }
        val settings = try { LoopbackConnection(portInput.text.toString().toInt(), chars) }
            catch (_: Exception) {
                deliveryView.text = "$id\n포트(1–65535)와 숨김 토큰을 확인하세요."
                return
            } finally { chars.fill('\u0000'); tokenInput.text.clear() }
        ++revision
        recordLoaded = false
        deliveryView.text = "$id\n전송 중 · 수신 미확인\n보고서 준비: 미확인 · 알림: 미확인"
        val accepted = rt.send(id, settings) { result ->
            runOnUiThread {
                if (destroyed || selected != id) return@runOnUiThread
                selectedRecord = result.record
                recordLoaded = result.problem == null
                deliveryView.text = "$id\n" + (result.problem?.let { DeliveryView.reason(it) + "\n" } ?: "") +
                    (if (result.record != null || result.problem == null) DeliveryView.render(result.record)
                    else "서버 수신: 미확인\n보고서 준비: 미확인 · 알림: 미확인")
                updateButtons()
            }
        }
        if (!accepted) { deliveryView.text = DeliveryView.reason(DeliveryReason.BUSY); loadSelected() }
        updateButtons()
    }

    private fun onPrimary() {
        val rt = runtime ?: return
        if (rt.sessionBusy) { runner?.stop(); return }
        if (cameraMode) startFlight() else startDemo()
    }

    private class Prepared(val cfg: SessionConfig, val model: String, val label: String, val source: () -> FrameSource)

    private fun startDemo() {
        if (!idle()) return
        launch("합성 묶음 확인 중", DemoBundle.BADGE, "추론 중", "demo-session", dim = false, readouts = false) { root ->
            val side = DemoBundle.install(root) { path -> assets.open("demo/$path").use { it.readBytes() } }
            val cfg = DemoBundle.config()
            Prepared(cfg, modelText(side, "합성 맵"), DemoFormat.label(side.classMapVersion)) {
                ImageFolderSource(File(root, "inputs/${cfg.inputPath}"), cfg.loop)
            }
        }
    }

    /** 직접 촬영: 폰 카메라 + `models/flight` 의 실제 모델. 사건은 own_capture 로 폰에 쌓이고 전송은 끝난 뒤 버튼으로만 한다. */
    private fun startFlight() {
        if (!idle()) return
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQUEST_CAMERA)
            return
        }
        val gpu = gpuBox.isChecked
        val airborne = airBox.isChecked
        val boxes = overlayBox.isChecked
        // 드론에 붙여 화면을 보지 않을 때만 밝기를 낮춘다(창 속성 — 기기 설정은 바꾸지 않는다).
        launch("모델 확인 중", DemoFlight.BADGE, "촬영 중", "demo-flight", dim = airborne && !boxes, readouts = true) { root ->
            when (val picked = DemoFlight.pick(root)) {
                is DemoFlight.Unavailable -> { runOnUiThread { if (!destroyed) blocked("촬영할 수 없습니다", picked.reason) }; null }
                is DemoFlight.Ready -> {
                    val side = picked.sidecar
                    Prepared(DemoFlight.config(picked.file, gpu, airborne, boxes), modelText(side, side.classMapVersion),
                        DemoFormat.label(side.classMapVersion)) {
                        camera(airborne)
                    }
                }
            }
        }
    }

    /** CameraX 바인딩은 메인 스레드에서 한다. 실행기 스레드는 바인딩이 끝날 때까지 기다린다. */
    private fun camera(airborne: Boolean): FrameSource {
        val latch = CountDownLatch(1)
        lateinit var cam: CameraSource
        runOnUiThread {
            cam = CameraSource(this, this, airborne = airborne)
            cam.start { latch.countDown() }
        }
        latch.await(10, TimeUnit.SECONDS)
        return cam
    }

    private fun brightness(value: Float) {
        val lp = window.attributes
        lp.screenBrightness = value
        window.attributes = lp
    }

    private fun launch(first: String, notice: String, liveTag: String, thread: String, dim: Boolean, readouts: Boolean,
        prepare: (File) -> Prepared?) {
        val rt = runtime ?: return
        if (!rt.beginSession()) return
        ++revision
        ++modelRevision
        selected = null
        choices = emptyList()
        events.set(choices)
        eventList.clearChoices()
        eventHeading.text = "추론이 끝나면 사건을 고를 수 있습니다"
        summaryView.text = "기록 중"
        deliveryView.text = "추론 종료 후 사건을 선택하세요."
        closeSheets()
        stageIdle = false
        sessionStartMs = null
        fps.reset()
        stage.clearFrame()
        stage.clock(null, null)
        stage.readouts(readouts)
        stage.setText(DemoStageView.Text("준비 중", title = first, notice = notice))
        updateButtons()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        brightness(if (dim) 0.01f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE)
        Thread({
            var sessionId: String? = null
            try {
                val root = requireNotNull(getExternalFilesDir(null))
                val prepared = prepare(root) ?: return@Thread
                if (destroyed) return@Thread
                runOnUiThread {
                    if (!destroyed) {
                        modelView.text = prepared.model
                        stage.boxLabel = prepared.label
                        // 상자 표시를 끄면 프레임이 화면으로 오지 않는다. 기록은 계속된다는 것만 알린다.
                        stage.setText(if (prepared.cfg.overlay) DemoStageView.Text(liveTag, live = true, notice = notice)
                            else DemoStageView.Text(liveTag, live = true, title = "화면 표시 끔",
                                detail = "검출과 사건은 계속 기록됩니다", notice = notice))
                    }
                }
                val session = SessionRunner(applicationContext, prepared.cfg, prepared.source, this)
                sessionId = session.sessionId
                synchronized(this) { runner = session; if (destroyed) session.stop() }
                if (!destroyed) session.run()
            } catch (e: Exception) {
                runOnUiThread { if (!destroyed) blocked("실행하지 못했습니다", e.javaClass.simpleName) }
            } finally {
                synchronized(this) { runner = null }
                rt.endSession()
                if (!destroyed) runOnUiThread {
                    window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    brightness(WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE)
                    refresh(sessionId)
                    updateButtons()
                }
            }
        }, thread).start()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQUEST_CAMERA) return
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) startFlight()
        else blocked("카메라 권한이 없습니다", "권한을 허용한 뒤 다시 시작하세요.")
    }

    private fun markStarted(now: Long) {
        if (sessionStartMs != null) return
        sessionStartMs = now
        stage.clock(now, null)
    }

    override fun show(bitmap: Bitmap, detections: List<Detection>, onDisplayed: (Long) -> Unit) {
        if (destroyed) { onDisplayed(SystemClock.elapsedRealtimeNanos()); return }
        runOnUiThread {
            if (!destroyed) {
                markStarted(SystemClock.elapsedRealtime())
                stage.show(bitmap, detections)
            }
            Choreographer.getInstance().postFrameCallback { onDisplayed(SystemClock.elapsedRealtimeNanos()) }
        }
    }

    /** 세션 실행기가 넘기는 상태 글. 화면에는 글 그대로가 아니라 읽은 값만 보인다. */
    override fun status(text: String) {
        if (destroyed) return
        val parsed = DemoStatus.parse(text)
        val now = SystemClock.elapsedRealtime()
        runOnUiThread { if (!destroyed) render(parsed, now) }
    }

    private fun render(status: DemoStatus, now: Long) {
        when (status) {
            is DemoStatus.Progress -> {
                markStarted(now)
                stage.readouts(true, fps.update(status.processed, now), status.tempC, status.batteryPct)
            }
            is DemoStatus.Ended -> {
                stage.clock(null, sessionStartMs?.let { now - it } ?: 0L)
                stage.setText(DemoStageView.Text("끝", title = "끝났습니다",
                    detail = "${DemoFormat.count(status.processed)}프레임 처리, ${DemoFormat.endReason(status.reason)}",
                    notice = stage.current.notice))
            }
            is DemoStatus.Note -> stage.setText(stage.current.copy(detail = status.text))
        }
    }

    override fun onStop() { tokenInput.text.clear(); super.onStop() }
    override fun onDestroy() {
        synchronized(this) { destroyed = true; runner?.stop() }
        tokenInput.text.clear()
        super.onDestroy()
    }

    private inner class EventAdapter : BaseAdapter() {
        private var rows = emptyList<DemoEventChoice>()
        fun set(value: List<DemoEventChoice>) { rows = value; notifyDataSetChanged() }
        override fun getCount() = rows.size
        override fun getItem(position: Int) = rows[position]
        override fun getItemId(position: Int) = position.toLong()
        override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
            val row = (convertView as? LinearLayout) ?: LinearLayout(this@DemoActivity).apply {
                gravity = Gravity.CENTER_VERTICAL
                background = ui.rowBackground()
                minimumHeight = ui.dp(46f)
                setPadding(ui.dp(14f), 0, ui.dp(12f), 0)
                addView(ui.text("", 15f, DemoPalette.INK), LinearLayout.LayoutParams(0, WRAP, 1f))
                addView(ui.text("", 13f, DemoPalette.GREY))
                layoutParams = AbsListView.LayoutParams(MATCH, WRAP)
            }
            val choice = rows[position]
            (row.getChildAt(0) as TextView).text = DemoEventLabel.title(choice)
            (row.getChildAt(1) as TextView).text = DemoEventLabel.detail(choice)
            return row
        }
    }

    private companion object {
        const val REQUEST_CAMERA = 41
        const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
        const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT
        const val NO_MODEL_YET = "시작하면 모델을 확인합니다."
    }
}

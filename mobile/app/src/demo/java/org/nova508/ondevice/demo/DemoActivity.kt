package org.nova508.ondevice.demo

import android.Manifest
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.provider.MediaStore
import android.text.InputType
import android.text.method.PasswordTransformationMethod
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
import org.json.JSONObject
import org.nova508.ondevice.BuildConfig
import org.nova508.ondevice.demo.report.ReplaySource
import org.nova508.ondevice.demo.delivery.*
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.input.CameraSource
import org.nova508.ondevice.input.FrameSource
import org.nova508.ondevice.input.ImageFolderSource
import org.nova508.ondevice.metrics.DeviceReadings
import org.nova508.ondevice.model.ModelSidecar
import org.nova508.ondevice.s1.android.WindowContent
import org.nova508.ondevice.session.SessionConfig
import org.nova508.ondevice.session.SessionRunner
import org.nova508.ondevice.session.UiSink
import java.io.File
import java.util.concurrent.CancellationException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * 시연 화면. 가운데에 카메라(또는 합성 그림)와 검출 상자를 크게 두고, 아래에 시작/정지 하나와 선택 몇 개만 둔다.
 * 사건 전송과 모델 정보는 위로 올라오는 판에 있다. 세션은 직접 촬영(폰 카메라와 실제 모델) 또는
 * 고정 합성 3장(대역 모델)이다. 전송은 추론이 끝난 세션에서 고른 한 건을 버튼으로만 시작한다.
 */
class DemoActivity : ComponentActivity(), UiSink {
    private lateinit var ui: DemoUi
    private lateinit var stage: DemoStageView
    private lateinit var primary: Button
    private lateinit var cameraTab: RadioButton
    private lateinit var synthTab: RadioButton
    private lateinit var videoTab: RadioButton
    private lateinit var gpuBox: CheckBox
    private lateinit var airBox: CheckBox
    private lateinit var overlayBox: CheckBox
    private lateinit var slowVideoBox: CheckBox
    private lateinit var optionRow: View
    private lateinit var synthNote: View
    private lateinit var summaryView: TextView
    private lateinit var openReportButton: Button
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
    private enum class Input { CAMERA, VIDEO, SYNTHETIC }
    private var input = Input.CAMERA
    private val cameraMode get() = input == Input.CAMERA
    private val videoMode get() = input == Input.VIDEO
    private val inputBadge get() = when (input) {
        Input.CAMERA -> DemoFlight.BADGE
        Input.VIDEO -> DemoVideo.BADGE
        Input.SYNTHETIC -> DemoBundle.BADGE
    }
    private var cancelSession = AtomicBoolean()
    private var pendingValidation: Intent? = null
    private var showBoxes = true
    private var onScreenCount: Int? = null
    private var onScreenClasses: String? = null
    private var latestDetections: List<Detection>? = null
    private val liveProfile = BuildConfig.LIVE_PREVIEW
    private val persistence = if (liveProfile == "2of3") DisplayPersistence() else null
    private var ownReplay = false
    private val effectiveThreshold get() = if (ownReplay) DemoDisplayThreshold.DEFAULT else displayThreshold
    private var stableBoxes: List<Detection> = emptyList()
    private var frameStats = DemoFrameLog.Stats()
    private var displayThreshold = DemoDisplayThreshold.DEFAULT
    private val displaySettings by lazy {
        val prefs = getSharedPreferences("demo-display", Context.MODE_PRIVATE)
        DemoDisplaySettings({ prefs.getInt("threshold_percent", DemoDisplayThreshold.DEFAULT.percent) },
            { prefs.edit().putInt("threshold_percent", it).apply() })
    }
    // 세션 스레드에서 현재 실행기의 로그만 읽는다.
    private var frameLog: DemoFrameLog? = null
    private var sessionStopDetail: String? = null
    /** 가운데 영역이 시작 전 안내(대기 · 시작 불가)를 보이는 중이다. 결과가 떠 있을 때는 안내로 덮지 않는다. */
    private var stageIdle = true
    private var sessionStartMs: Long? = null
    @Volatile private var runner: SessionRunner? = null
    @Volatile private var destroyed = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = DemoUi(this)
        displayThreshold = displaySettings.threshold
        stage = DemoStageView(this)
        stage.setThresholdNotice(displayThreshold.percent)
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
        if (savedInstanceState?.getBoolean(VIDEO_SELECTED) == true) videoTab.isChecked = true else showIdle()
        updateButtons()
        if (savedInstanceState == null) acceptValidationIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        acceptValidationIntent(intent)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        outState.putBoolean(VIDEO_SELECTED, videoMode)
        super.onSaveInstanceState(outState)
    }

    private fun topBar(): View {
        cameraTab = ui.tab("카메라").apply { id = View.generateViewId(); isChecked = true; typeface = Typeface.DEFAULT_BOLD }
        synthTab = ui.tab("합성").apply { id = View.generateViewId() }
        videoTab = ui.tab("영상").apply { id = View.generateViewId() }
        val tabs = RadioGroup(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(cameraTab, RadioGroup.LayoutParams(WRAP, MATCH))
            addView(videoTab, RadioGroup.LayoutParams(WRAP, MATCH))
            if (!BuildConfig.HAS_EMBEDDED_MODEL) addView(synthTab, RadioGroup.LayoutParams(WRAP, MATCH))
            setOnCheckedChangeListener { _, id ->
                when (id) {
                    cameraTab.id -> selectMode(Input.CAMERA)
                    videoTab.id -> selectMode(Input.VIDEO)
                    synthTab.id -> selectMode(Input.SYNTHETIC)
                }
            }
        }
        return LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(ui.dp(16f), 0, ui.dp(4f), 0)
            addView(ui.text("SHIELD", 18f, DemoPalette.INK, bold = true).apply { letterSpacing = 0.12f })
            val subtitle = if (BuildConfig.HAS_EMBEDDED_MODEL) ui.text("도장 검사", 13f, DemoPalette.GREY) else View(context)
            addView(subtitle, LinearLayout.LayoutParams(0, WRAP, 1f).apply { leftMargin = ui.dp(8f) })
            addView(tabs, LinearLayout.LayoutParams(WRAP, MATCH))
            // 입력 고르기와 헷갈리지 않게 테두리 단추로 둔다.
            addView(ui.outlined("정보", small = true).apply { setOnClickListener { openSheet(infoSheet) } },
                LinearLayout.LayoutParams(WRAP, ui.dp(32f)).apply { leftMargin = ui.dp(10f); rightMargin = ui.dp(12f) })
        }
    }

    private fun savedChip(label: String, key: String, initial: Boolean): CheckBox {
        val prefs = getSharedPreferences("demo-live", Context.MODE_PRIVATE)
        val chip = ui.chip(label, if (liveProfile.isEmpty()) initial else prefs.getBoolean(key, initial))
        if (liveProfile.isNotEmpty()) chip.setOnCheckedChangeListener { button, checked ->
            button.text = DemoFormat.chip(label, checked)
            prefs.edit().putBoolean(key, checked).apply()
        }
        return chip
    }

    private fun deck(): View {
        gpuBox = savedChip(DemoFormat.PHONE_GPU, "gpu", true).apply { isSingleLine = true }
        overlayBox = savedChip("상자 표시", "boxes", true)
        optionRow = LinearLayout(this).apply {
            addView(gpuBox, LinearLayout.LayoutParams(WRAP, MATCH))
            addView(overlayBox, LinearLayout.LayoutParams(WRAP, MATCH).apply { leftMargin = ui.dp(8f) })
        }
        synthNote = ui.text("고정 합성 그림 3장을 대역 모델로 추론합니다", 13f, DemoPalette.GREY).apply {
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
        }
        primary = ui.primary("촬영 시작").apply { setOnClickListener { onPrimary() } }
        summaryView = ui.text("촬영을 시작하면 검출 수가 표시됩니다", 14f, DemoPalette.INK, bold = true)
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(ui.dp(16f), ui.dp(12f), ui.dp(16f), ui.dp(12f))
            // 선택 줄과 합성 안내는 같은 자리를 쓴다. 입력을 바꿔도 시작 단추의 위치가 움직이지 않는다.
            addView(FrameLayout(context).apply {
                addView(optionRow, FrameLayout.LayoutParams(WRAP, MATCH))
                addView(synthNote, FrameLayout.LayoutParams(MATCH, MATCH))
            }, LinearLayout.LayoutParams(MATCH, ui.dp(40f)))
            addView(primary, LinearLayout.LayoutParams(MATCH, ui.dp(54f)).apply { topMargin = ui.dp(12f) })
            addView(summaryView, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(12f) })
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
            // isSingleLine이 입력 변환기를 교체해 토큰이 보일 수 있다(11-27 실폰 확인).
            // 한 줄로 설정한 뒤 비밀번호 변환기를 다시 지정한다.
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
        airBox = savedChip("드론 탑재", "air", false)
        slowVideoBox = savedChip("모든 프레임 처리(느린 재생)", "slow", false)
        openSendButton = ui.outlined("사건 전송").apply { setOnClickListener { openSheet(sendSheet) } }
        openReportButton = ui.outlined("저장된 묶음").apply {
            setOnClickListener {
                closeSheets()
                startActivity(Intent(this@DemoActivity, org.nova508.ondevice.demo.report.ReportActivity::class.java))
            }
        }
        val notes = buildList {
            add("직접 촬영에는 정답 표시가 없습니다. 화면의 검출은 정확도 평가가 아닙니다.")
            if (!BuildConfig.HAS_EMBEDDED_MODEL) add("합성 입력은 랜덤 초기화 대역 모델로 연결만 점검합니다.")
            add("지금 화면은 현재 보이는 프레임의 검출 수입니다. 검출된 프레임은 검출이 한 개 이상 나온 프레임을 한 번씩 셉니다.")
            if (persistence != null) add("지금 화면은 최근 3프레임 중 2회 확인된 상자입니다. 검출된 프레임 누계는 지속 필터 적용 전입니다.")
            add("추론 ms는 기기에서 최근 기록한 한 프레임의 모델 실행 시간입니다.")
            add("모든 계산은 이 폰 안에서 합니다. GPU 가속은 폰의 그래픽 칩을 쓰는 것이고, 끄면 폰 CPU로 계산합니다(느림).")
            add("‘사건 전송’은 사건 본문 한 건을 보냅니다. ‘저장된 묶음’에서는 선택한 손촬영의 설명과 대표 사진을 USB로 보낼 수 있습니다.")
        }
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(modelView)
            addView(ui.text("앱 버전 ${BuildConfig.VERSION_NAME} · 빌드 기본 ${DemoDisplayThreshold.DEFAULT.percent}%",
                13f, DemoPalette.GREY))
            addView(ui.hairline(), LinearLayout.LayoutParams(MATCH, ui.dp(1f)).apply { topMargin = ui.dp(14f) })
            addView(ui.text("표시 기준", 14f, DemoPalette.INK, bold = true),
                LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(14f) })
            addView(displayThresholdOptions(), LinearLayout.LayoutParams(MATCH, ui.dp(40f)))
            addView(airBox, LinearLayout.LayoutParams(WRAP, ui.dp(42f)).apply { topMargin = ui.dp(14f) })
            addView(slowVideoBox, LinearLayout.LayoutParams(WRAP, ui.dp(42f)).apply { topMargin = ui.dp(14f) })
            addView(openReportButton, LinearLayout.LayoutParams(WRAP, ui.dp(42f)).apply { topMargin = ui.dp(10f) })
            addView(openSendButton, LinearLayout.LayoutParams(WRAP, ui.dp(42f)).apply { topMargin = ui.dp(10f) })
            for (note in notes) {
                addView(ui.text(note, 13f, DemoPalette.GREY).apply { setLineSpacing(ui.dp(3f).toFloat(), 1f) },
                    LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = ui.dp(12f) })
            }
        }
    }

    private fun displayThresholdOptions() = RadioGroup(this).apply {
        orientation = LinearLayout.HORIZONTAL
        val options = DemoDisplayThreshold.options.associateWith { threshold ->
            ui.tab("${threshold.percent}%").apply {
                id = View.generateViewId()
                if (DemoDisplayThreshold.options.size > 3) setPadding(ui.dp(2f), 0, ui.dp(2f), 0)
                addView(this, RadioGroup.LayoutParams(0, MATCH, 1f))
            }
        }
        check(options.getValue(displayThreshold).id)
        setOnCheckedChangeListener { _, id ->
            val next = options.entries.firstOrNull { it.value.id == id }?.key ?: return@setOnCheckedChangeListener
            displaySettings.threshold = next
            if (displayThreshold != next) {
                persistence?.reset()
                stableBoxes = emptyList()
            }
            displayThreshold = next
            stage.setThresholdNotice(effectiveThreshold.percent)
            if (!stageIdle) redrawDetections()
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
        if (stageIdle && input != Input.SYNTHETIC) checkModel()
        startPendingValidation()
    }

    private fun idle(): Boolean = runtime?.let { !it.busy && !it.sessionBusy } == true

    private fun selectMode(mode: Input) {
        if (input == mode) return
        input = mode
        summaryView.text = when (mode) {
            Input.CAMERA -> "촬영을 시작하면 검출 수가 표시됩니다"
            Input.VIDEO -> "재생을 시작하면 검출 수가 표시됩니다"
            Input.SYNTHETIC -> "추론을 시작하면 검출 수가 표시됩니다"
        }
        for ((tab, state) in listOf(cameraTab to Input.CAMERA, videoTab to Input.VIDEO, synthTab to Input.SYNTHETIC)) {
            tab.typeface = if (mode == state) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        }
        showIdle()
        updateButtons()
    }

    private fun showIdle() {
        ownReplay = false
        stage.setThresholdNotice(displayThreshold.percent)
        stageIdle = true
        sessionStartMs = null
        latestDetections = null
        stage.clearFrame()
        stage.clock(null, null)
        stage.readouts(false)
        stage.setThermalNotice(null)
        if (input != Input.SYNTHETIC) {
            modelView.text = "모델 확인 중"
            stage.setText(DemoStageView.Text("대기", title = "모델 확인 중", notice = inputBadge))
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
        val mode = input
        if (mode == Input.VIDEO && !BuildConfig.HAS_EMBEDDED_MODEL) {
            blockedFlight("영상 재생에는 내장 모델이 필요합니다.")
            return
        }
        rt.io.execute {
            val picked = try { getExternalFilesDir(null)?.let(::pickFlightModel) } catch (_: Exception) { null }
            runOnUiThread {
                if (destroyed || version != modelRevision || rt.sessionBusy || !stageIdle || input != mode) return@runOnUiThread
                when (picked) {
                    is DemoFlight.Ready -> {
                        modelView.text = flightModelText(picked)
                        stage.setText(if (mode == Input.CAMERA) DemoStageView.Text("대기", title = "촬영 준비됨",
                            detail = "도장면이 화면을 가득 채우게\n1~2 m 거리\n천천히 움직이기", notice = inputBadge)
                        else DemoStageView.Text("대기", title = "선박 촬영 영상을 골라 주세요", notice = inputBadge))
                    }
                    is DemoFlight.Unavailable -> blockedFlight(picked.reason)
                    null -> blockedFlight("앱 저장소를 읽지 못했습니다.")
                }
            }
        }
    }

    private fun pickFlightModel(root: File): DemoFlight.Model {
        val packaged = if (BuildConfig.HAS_EMBEDDED_MODEL) {
            val dir = DemoFlight.EMBEDDED_ASSET_DIR
            DemoFlight.EmbeddedAssets({ assets.list(dir) }, { assets.open("$dir/$it") })
        } else null
        return DemoFlight.pick(root, packaged)
    }

    private fun blockedFlight(reason: String) {
        modelView.text = reason
        blocked(if (videoMode) "영상을 재생할 수 없습니다" else "촬영할 수 없습니다", reason)
    }

    private fun flightModelText(model: DemoFlight.Ready) =
        modelText(model.sidecar, model.sidecar.classMapVersion, if (model.embedded) "내장 모델" else "모델")

    private fun blocked(title: String, detail: String, notice: String = inputBadge) {
        stageIdle = notice != DemoValidationVideo.BADGE
        ++modelRevision
        latestDetections = null
        stage.clearFrame()
        stage.clock(null, null)
        stage.readouts(false)
        stage.setThermalNotice(null)
        stage.setText(DemoStageView.Text("시작 불가", title = title, detail = detail,
            notice = notice))
    }

    private fun modelText(side: ModelSidecar, map: String, title: String = "모델") =
        "$title  ${side.modelId}\n버전  ${side.modelVersion}\n파일 해시  ${side.artifactSha256.take(12)}\n분류표  $map"

    private fun updateButtons() {
        val rt = runtime
        val running = rt?.sessionBusy == true
        val idle = rt != null && !rt.busy && !running
        primary.isEnabled = rt != null && (running || (!rt.busy && (!videoMode || BuildConfig.HAS_EMBEDDED_MODEL)))
        primary.text = if (running) "정지" else when (input) {
            Input.CAMERA -> "촬영 시작"
            Input.VIDEO -> "영상 선택"
            Input.SYNTHETIC -> "합성 3장 추론"
        }
        ui.paint(primary, if (running) DemoPalette.INK else DemoPalette.ACCENT)
        cameraTab.isEnabled = idle
        synthTab.isEnabled = idle
        videoTab.isEnabled = idle
        optionRow.visibility = if (input != Input.SYNTHETIC) View.VISIBLE else View.INVISIBLE
        synthNote.visibility = if (input == Input.SYNTHETIC) View.VISIBLE else View.GONE
        airBox.visibility = if (cameraMode) View.VISIBLE else View.GONE
        slowVideoBox.visibility = if (videoMode && BuildConfig.HAS_EMBEDDED_MODEL) View.VISIBLE else View.GONE
        for (box in listOf(gpuBox, airBox, overlayBox, slowVideoBox)) {
            box.isEnabled = idle
            box.alpha = if (idle) 1f else 0.45f
        }
        openReportButton.isEnabled = rt != null && !running
        openSendButton.isEnabled = rt != null && !running
        // 이전 Activity의 추론 종료 직후에도 새 화면에서 직접 상태를 다시 읽을 수 있다.
        refreshButton.isEnabled = rt != null
        eventList.isEnabled = idle
        portInput.isEnabled = idle
        tokenInput.isEnabled = idle
        sendButton.isEnabled = idle && selected != null && recordLoaded && DeliveryView.canSend(selectedRecord)
        sendButton.text = if (selectedRecord == null) "선택한 사건 1건 전송" else "선택한 사건 1건 수동 재시도"
    }

    private fun updateDetectionSummary() {
        val summary = DemoFormat.frameSummary(onScreenCount, frameStats.detectedFrames(effectiveThreshold), frameStats.processed)
        val value = onScreenClasses?.let { "$summary\n$it" } ?: summary
        if (summaryView.text != value) summaryView.text = value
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
                startPendingValidation()
            }
        }
        if (!accepted) { deliveryView.text = DeliveryView.reason(DeliveryReason.BUSY); loadSelected() }
        updateButtons()
    }

    private fun onPrimary() {
        val rt = runtime ?: return
        if (rt.sessionBusy) { requestStop(); return }
        when (input) {
            Input.CAMERA -> startFlight()
            Input.VIDEO -> if (idle() && BuildConfig.HAS_EMBEDDED_MODEL) openVideoPicker()
            Input.SYNTHETIC -> startDemo()
        }
    }

    private fun openVideoPicker() {
        // Samsung의 사진 선택기가 최대 개수 없이도 확인 단추를 표시한 기기에서는 문서 선택기로 한 건을 연다.
        val picker = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            !Build.MANUFACTURER.equals("samsung", ignoreCase = true)) {
            Intent(MediaStore.ACTION_PICK_IMAGES)
        } else {
            Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, false)
        }
        picker.type = "video/*"
        try {
            startActivityForResult(picker, REQUEST_VIDEO)
        } catch (_: ActivityNotFoundException) {
            blocked("영상을 선택할 수 없습니다", "이 기기에서 영상 선택기를 열지 못했습니다.")
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_VIDEO && resultCode == RESULT_OK && videoMode) {
            data?.data?.let { startVideo(VideoInput.Gallery(it)) }
        }
    }

    private fun acceptValidationIntent(intent: Intent) {
        val cameraImport = intent.hasExtra(CameraImport.EXTRA)
        if (!cameraImport && !intent.hasExtra(DemoValidationVideo.EXTRA) &&
            !(liveProfile.isNotEmpty() && intent.hasExtra(DemoValidationVideo.OWN_EXTRA))) return
        if (cameraImport && !idle()) return
        pendingValidation = intent
        if (runtime?.sessionBusy == true) requestStop()
        startPendingValidation()
    }

    private fun startPendingValidation() {
        val request = pendingValidation ?: return
        if (destroyed || runtime?.let { it.sessionBusy || it.busy } == true) return
        pendingValidation = null
        videoTab.isChecked = true
        val importing = request.hasExtra(CameraImport.EXTRA)
        val own = !importing && liveProfile.isNotEmpty() && request.hasExtra(DemoValidationVideo.OWN_EXTRA)
        val (dir, extra) = when {
            importing -> CameraImport.DIRECTORY to CameraImport.EXTRA
            own -> "rehearsal" to DemoValidationVideo.OWN_EXTRA
            else -> DemoValidationVideo.DIRECTORY to DemoValidationVideo.EXTRA
        }
        val origin = if (importing) try {
            val raw = request.getStringExtra(CameraImport.PROVENANCE_EXTRA)
            ReplaySource.parse(raw?.let(::JSONObject), Build.MODEL)
        } catch (e: Exception) {
            blockedCameraImport((e as? IllegalArgumentException)?.message ?: "일반 카메라 원본 정보를 확인하세요")
            return
        } else null
        val video = try {
            DemoValidationVideo.resolve(getExternalFilesDir(dir),
                request.getStringExtra(extra))
        } catch (e: IllegalArgumentException) {
            blockedValidation(e.message ?: "검증 영상의 파일 이름이 잘못되었습니다.")
            return
        } catch (e: IllegalStateException) {
            blockedValidation(e.message ?: "검증 영상을 열 수 없습니다.")
            return
        }
        if (!BuildConfig.HAS_EMBEDDED_MODEL || runtime == null) {
            blockedValidation("검증 영상 재생에 필요한 내장 모델 또는 앱 저장소를 사용할 수 없습니다.")
            return
        }
        startVideo(VideoInput.Validation(video, own, origin))
    }

    private fun blockedValidation(reason: String) =
        blocked("검증 영상을 재생할 수 없습니다", reason, DemoValidationVideo.BADGE)

    private fun blockedCameraImport(reason: String) =
        blocked("일반 카메라 촬영분을 열 수 없습니다", reason, "일반 카메라 촬영분")

    private fun requestStop() {
        synchronized(this) {
            runner?.stop()
            cancelSession.set(true)
        }
    }

    private class Prepared(
        val cfg: SessionConfig,
        val model: String,
        val detectionTypes: DemoDetectionTypes,
        val cachedVideo: File? = null,
        val source: () -> FrameSource,
    )

    private fun startDemo() {
        if (!idle()) return
        launch("합성 묶음 확인 중", DemoBundle.BADGE, "추론 중", "demo-session", dim = false, readouts = false) { root, _ ->
            val side = DemoBundle.install(root) { path -> assets.open("demo/$path").use { it.readBytes() } }
            val cfg = DemoBundle.config()
            Prepared(cfg, modelText(side, "합성 맵"), DemoDetectionTypes(side.classMapForEvents())) {
                ImageFolderSource(File(root, "inputs/${cfg.inputPath}"), cfg.loop)
            }
        }
    }

    /** 직접 촬영 사건은 own_capture로 저장하고 세션 종료 뒤 버튼으로만 전송한다. */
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
        launch("모델 확인 중", DemoFlight.BADGE, "촬영 중", "demo-flight", dim = airborne && !boxes,
            readouts = true, boxes = boxes) { root, _ ->
            when (val picked = pickFlightModel(root)) {
                is DemoFlight.Unavailable -> { runOnUiThread { if (!destroyed) blockedFlight(picked.reason) }; null }
                is DemoFlight.Ready -> {
                    val side = picked.sidecar
                    Prepared(DemoFlight.config(picked.path, gpu, airborne, overlay = !airborne || boxes), flightModelText(picked),
                        DemoDetectionTypes(side.classMapForEvents())) {
                        camera(airborne)
                    }
                }
            }
        }
    }

    private sealed interface VideoInput {
        data class Gallery(val uri: Uri) : VideoInput
        data class Validation(
            val file: File, val ownRehearsal: Boolean = false, val replaySource: ReplaySource? = null,
        ) : VideoInput
    }

    private fun startVideo(source: VideoInput) {
        if (!idle() || !BuildConfig.HAS_EMBEDDED_MODEL) return
        val gpu = gpuBox.isChecked
        val directFile = source as? VideoInput.Validation
        val ownRehearsal = directFile?.ownRehearsal == true
        val cameraImport = directFile?.replaySource
        val slow = ownRehearsal || cameraImport != null || slowVideoBox.isChecked
        val validationFile = directFile?.file
        val validation = validationFile != null
        val badge = when {
            cameraImport != null -> "일반 카메라 촬영분 · 폰에서 다시 검출"
            ownRehearsal -> "직접 촬영 리허설, 정확도 평가 아님"
            validation -> DemoValidationVideo.BADGE
            else -> DemoVideo.BADGE
        }
        launch("영상 불러오는 중", badge, if (slow) "느린 재생" else "재생 중", "demo-video", dim = false,
            readouts = true, boxes = ownRehearsal || overlayBox.isChecked, rehearsal = ownRehearsal) { root, cancelled ->
            when (val picked = pickFlightModel(root)) {
                is DemoFlight.Unavailable -> {
                    runOnUiThread {
                        if (!destroyed) {
                            if (validation) blockedValidation(picked.reason) else blockedFlight(picked.reason)
                        }
                    }
                    null
                }
                is DemoFlight.Ready -> {
                    val cfg = DemoVideo.config(picked.path, gpu, slow, validation && !ownRehearsal && cameraImport == null).let {
                        when {
                            cameraImport != null -> it.copy(inputPath = "own-camera-video", tag = "demo-own-camera-import", saveEventFrames = true)
                            ownRehearsal -> it.copy(inputPath = "own-rehearsal-video", tag = "demo-own-rehearsal")
                            else -> it
                        }
                    }
                    val file = when (source) {
                        is VideoInput.Validation -> source.file
                        is VideoInput.Gallery -> DemoVideo.copyToCache(cacheDir, cancelled, if (liveProfile.isEmpty()) 0L else DemoSpaceGuard.MIN_FREE_BYTES) {
                            checkNotNull(contentResolver.openInputStream(source.uri)) { "선택한 영상을 읽지 못했습니다." }
                        }
                    }
                    try {
                        cameraImport?.verifyFile(file)
                    } catch (e: IllegalArgumentException) {
                        runOnUiThread { if (!destroyed) blockedCameraImport(e.message ?: "일반 카메라 재생 파일 확인 필요") }
                        return@launch null
                    }
                    val cachedVideo = if (validation) null else file
                    Prepared(cfg, flightModelText(picked), DemoDetectionTypes(picked.sidecar.classMapForEvents()), cachedVideo) {
                        val longest = maxOf(picked.sidecar.inputW, picked.sidecar.inputH)
                        DemoVideoSource(DemoVideoDecoder(file, longest, cancelled), cancelled, validationFile, ownRehearsal, cameraImport)
                    }
                }
            }
        }
    }

    /** CameraX 바인딩은 메인 스레드에서 한다. 실행기 스레드는 바인딩이 끝날 때까지 기다린다. */
    private fun camera(airborne: Boolean): FrameSource {
        val latch = CountDownLatch(1)
        val cam = CameraSource(this, this, airborne = airborne)
        runOnUiThread {
            cam.start { latch.countDown() }
        }
        val bound = latch.await(10, TimeUnit.SECONDS)
        if (liveProfile.isNotEmpty() && (!bound || cam.bindError != null)) {
            cam.close()
            sessionStopDetail = "카메라를 열지 못했습니다. 권한과 다른 카메라 앱을 확인하세요."
            error("camera_bind_failed")
        }
        return cam
    }

    private fun brightness(value: Float) {
        val lp = window.attributes
        lp.screenBrightness = value
        window.attributes = lp
    }

    private fun launch(first: String, notice: String, liveTag: String, thread: String, dim: Boolean, readouts: Boolean,
                       boxes: Boolean = true, rehearsal: Boolean = false,
                       prepare: (File, () -> Boolean) -> Prepared?) {
        val rt = runtime ?: return
        if (!rt.beginSession()) return
        val cancellation = AtomicBoolean()
        cancelSession = cancellation
        val isVideo = videoMode
        ownReplay = rehearsal
        stage.setThresholdNotice(effectiveThreshold.percent)
        ++revision
        ++modelRevision
        selected = null
        choices = emptyList()
        events.set(choices)
        eventList.clearChoices()
        eventHeading.text = "추론이 끝나면 사건을 고를 수 있습니다"
        persistence?.reset()
        stableBoxes = emptyList()
        showBoxes = boxes
        latestDetections = null
        onScreenCount = null
        onScreenClasses = null
        frameStats = DemoFrameLog.Stats()
        updateDetectionSummary()
        deliveryView.text = "추론 종료 후 사건을 선택하세요."
        closeSheets()
        stageIdle = false
        sessionStartMs = null
        fps.reset()
        stage.clearFrame()
        stage.clock(null, null)
        stage.readouts(readouts)
        stage.setThermalNotice(null)
        stage.setText(DemoStageView.Text("준비 중", title = first, notice = notice))
        updateButtons()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        brightness(if (dim) 0.01f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE)
        Thread({
            var sessionId: String? = null
            var cachedVideo: File? = null
            try {
                val readings = DeviceReadings(applicationContext)
                if (blocksThermalStart(readings, notice)) return@Thread
                val root = requireNotNull(getExternalFilesDir(null))
                val space = DemoSpaceGuard(SystemClock::elapsedRealtime) { minOf(root.usableSpace, filesDir.usableSpace) }
                if (liveProfile.isNotEmpty() && space.low()) {
                    runOnUiThread { if (!destroyed) blocked("시작할 수 없습니다", "저장 공간이 부족합니다. 공간을 확보한 뒤 다시 시작하세요.", notice) }
                    return@Thread
                }
                val prepared = prepare(root, cancellation::get) ?: return@Thread
                cachedVideo = prepared.cachedVideo
                if (destroyed || cancellation.get()) return@Thread
                if (blocksThermalStart(readings, notice)) return@Thread
                runOnUiThread {
                    if (!destroyed) {
                        modelView.text = prepared.model
                        stage.detectionTypes = prepared.detectionTypes
                        // 드론 탑재 상태에서 상자를 끈 경우에는 미리보기도 끈다.
                        stage.setText(if (prepared.cfg.overlay) DemoStageView.Text(liveTag, live = true, notice = notice)
                            else DemoStageView.Text(liveTag, live = true, title = "화면 표시 끔",
                                detail = "검출과 사건은 계속 기록됩니다", notice = notice))
                    }
                }
                val session = SessionRunner(applicationContext, prepared.cfg,
                    { displaySettings.recordThreshold(prepared.source(), liveProfile, if (rehearsal) DemoDisplayThreshold.DEFAULT else null) }, this,
                    storageStop = if (liveProfile.isEmpty()) null else ({
                        space.low().also { if (it) sessionStopDetail = "저장 공간 부족 — 촬영을 종료했습니다" }
                    }),
                    onCpuFallback = { if (liveProfile.isNotEmpty()) runOnUiThread {
                        if (!destroyed && cancelSession === cancellation) {
                            stage.setText(stage.current.copy(detail = "GPU를 열지 못해 폰 CPU로 계산 중"))
                        }
                    } },
                    nmsProfile = packagedNmsProfile(), thermalStopStatus = DemoThermal.STOP_STATUS, onThermal = { sample, stopping ->
                        if (stopping) sessionStopDetail = DemoThermal.stopDetail(sample)
                        else {
                            val warning = DemoThermal.warning(sample)
                            runOnUiThread {
                                if (!destroyed && cancelSession === cancellation) stage.setThermalNotice(warning)
                            }
                        }
                    })
                synchronized(this) {
                    if (destroyed || cancellation.get()) return@Thread
                    runner = session
                }
                sessionId = session.sessionId
                frameLog = DemoFrameLog(File(root, "sessions/${session.sessionId}/frames.jsonl"))
                session.run()
            } catch (_: CancellationException) {
                cancellation.set(true)
            } catch (e: Exception) {
                runOnUiThread {
                    if (!destroyed && !cancellation.get()) {
                        if (e.message == "storage_low") blocked("저장 공간이 부족합니다", "공간을 확보한 뒤 다시 시작하세요.")
                        else if (notice == DemoValidationVideo.BADGE) blockedValidation("검증 영상 파일을 읽지 못했습니다.")
                        else if (isVideo) blocked("영상을 재생할 수 없습니다", "선택한 영상을 읽지 못했습니다.")
                        else blocked("실행하지 못했습니다", e.javaClass.simpleName)
                    }
                }
            } finally {
                cachedVideo?.delete()
                frameLog = null
                sessionStopDetail = null
                synchronized(this) { runner = null }
                rt.endSession()
                if (!destroyed) runOnUiThread {
                    window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    brightness(WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE)
                    if (cancellation.get() && sessionId == null) showIdle()
                    refresh(sessionId)
                    updateButtons()
                    startPendingValidation()
                }
            }
        }, thread).start()
    }

    private fun blocksThermalStart(readings: DeviceReadings, notice: String): Boolean {
        val sample = readings.battery().put("thermal_status", readings.thermalStatus())
        if (!DemoThermal.blocksStart(sample)) return false
        runOnUiThread {
            if (!destroyed) blocked("시작할 수 없습니다", DemoThermal.START_BLOCKED, notice)
        }
        return true
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQUEST_CAMERA || !cameraMode) return
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) startFlight()
        else blocked("카메라 권한이 없습니다", if (liveProfile.isNotEmpty() &&
            !shouldShowRequestPermissionRationale(Manifest.permission.CAMERA))
            "폰 설정 → 앱 → SHIELD → 권한에서 카메라를 허용하세요." else "권한을 허용한 뒤 다시 시작하세요.")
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
                latestDetections = detections
                persistence?.let { stableBoxes = it.advance(effectiveThreshold.visible(detections), bitmap.width, bitmap.height) }
                redrawDetections(bitmap)
            }
            Choreographer.getInstance().postFrameCallback { onDisplayed(SystemClock.elapsedRealtimeNanos()) }
        }
    }

    private fun redrawDetections(bitmap: Bitmap? = null) {
        val visible = latestDetections?.let { if (persistence != null) stableBoxes else effectiveThreshold.visible(it) }
        val boxes = if (showBoxes) visible.orEmpty() else emptyList()
        if (bitmap != null) stage.show(bitmap, boxes) else stage.setDetections(boxes)
        val classes = visible?.let(stage.detectionTypes::summary)
        if (bitmap == null || onScreenCount != visible?.size || onScreenClasses != classes) {
            onScreenCount = visible?.size
            onScreenClasses = classes
            updateDetectionSummary()
        }
    }

    /** 세션 실행기가 넘기는 상태 글. 화면에는 글 그대로가 아니라 읽은 값만 보인다. */
    override fun status(text: String) {
        if (destroyed) return
        val parsed = DemoStatus.parse(text)
        val now = SystemClock.elapsedRealtime()
        val stats = if (parsed is DemoStatus.Note) null else runCatching { frameLog?.read() }.getOrNull()
        val skipped = if (parsed is DemoStatus.Ended && videoMode) runCatching {
            val root = requireNotNull(getExternalFilesDir(null))
            val footer = File(root, "sessions/${parsed.session}/footer.json")
            JSONObject(footer.readText()).getLong("frames_dropped_pacing")
        }.getOrNull() else null
        val stopDetail = sessionStopDetail
        runOnUiThread { if (!destroyed) render(parsed, now, stats, skipped, stopDetail) }
    }

    private fun render(status: DemoStatus, now: Long, stats: DemoFrameLog.Stats?, skipped: Long?, stopDetail: String?) {
        if (stats != null) {
            frameStats = stats
            updateDetectionSummary()
        }
        when (status) {
            is DemoStatus.Progress -> {
                markStarted(now)
                stage.readouts(true, fps.update(status.processed, now), status.tempC, status.batteryPct, stats?.inferenceMs)
            }
            is DemoStatus.Ended -> {
                stage.setThermalNotice(stopDetail)
                stage.clock(null, sessionStartMs?.let { now - it } ?: 0L)
                val counts = "${DemoFormat.count(status.processed)}프레임 처리" +
                    (skipped?.let { " · ${DemoFormat.count(it)}프레임 건너뜀" } ?: "")
                val reason = DemoFormat.endReason(status.reason)
                stage.setText(DemoStageView.Text("끝", title = "끝났습니다",
                    detail = if (stopDetail != null || (videoMode && skipped != null && status.reason == "completed"))
                        counts else "$counts · $reason",
                    notice = stage.current.notice))
            }
            is DemoStatus.Note -> stage.setText(stage.current.copy(detail = status.text))
        }
    }

    override fun onStop() {
        if (liveProfile.isNotEmpty() && cameraMode && runtime?.sessionBusy == true) requestStop()
        tokenInput.text.clear()
        super.onStop()
    }
    override fun onDestroy() {
        destroyed = true
        requestStop()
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
        const val REQUEST_VIDEO = 42
        const val VIDEO_SELECTED = "demo.videoSelected"
        const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
        const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT
        const val NO_MODEL_YET = "시작하면 모델을 확인합니다."
    }
}

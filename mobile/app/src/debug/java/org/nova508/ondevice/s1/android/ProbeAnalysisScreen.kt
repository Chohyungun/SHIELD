package org.nova508.ondevice.s1.android

import android.app.Activity
import android.os.Build
import android.os.Bundle
import android.widget.*
import org.nova508.ondevice.events.EventQueue
import org.nova508.ondevice.s1.app.*
import org.nova508.ondevice.s1.explain.CancelToken
import org.nova508.ondevice.s1.explain.RequestCheck
import org.nova508.ondevice.s1.json.JStr
import java.io.File
import java.time.Instant
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/** 격리 검사 화면의 debug 전용 수명 경계. 생산 Screen/DB/분석 함수를 그대로 사용한다.
 * 기본 저장소의 실제 UI 경로는 별도 E23으로 검사한다. 닫기 정책을 main 소스에 섞지 않는다. */
open class ProbeAnalysisScreen : Activity() {
    private lateinit var body: ScreenContent
    private lateinit var content: LinearLayout
    private lateinit var status: TextView
    private val io = Executors.newSingleThreadExecutor()
    private val cancelled = AtomicBoolean(false)
    private lateinit var queue: EventQueue
    private lateinit var db: AnalysisDb
    private var session: S1Session? = null

    protected open val startsAnalysis = true
    protected open fun closeStorage(close: () -> Unit) = close()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (startsAnalysis) showAnalysis(applicationContext)
    }

    protected fun showAnalysis(storageContext: android.content.Context) {
        body = ScreenContent(this)
        status = TextView(this).apply { textSize = 16f; text = "저장 기록 읽는 중" }
        WindowContent.install(this, LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            // 스크롤 바깥: 배지와 재생 표지는 항상 보인다.
            addView(TextView(context).apply { text = Screen.BADGE; textSize = 20f })
            addView(TextView(context).apply { text = Screen.REPLAY_NOTE; textSize = 16f })
            addView(status)
            addView(body, LinearLayout.LayoutParams(-1, 0, 1f))
        })
        work {
            queue = EventQueue(storageContext)
            db = AnalysisDb(storageContext, BlobFiles(File(storageContext.filesDir, "s1/blobs")))
            AnalysisStartup.recover(db)
            session = S1SessionCheck.run(AndroidAssets(assets))
            events()
        }
    }

    private fun work(action: () -> Unit) {
        if (cancelled.get()) return
        io.execute {
            try { action() } catch (t: Throwable) {
                if (t is VirtualMachineError && t !is OutOfMemoryError) throw t
                show { status.text = "설명 차단 · S1C_SCREEN_IO · ${t.javaClass.simpleName}: ${t.message}" }
            }
        }
    }
    private fun show(action: () -> Unit) = runOnUiThread { if (!cancelled.get()) action() }
    private fun text(s: String) { content.addView(TextView(this).apply { text = s; textSize = 16f; setTextIsSelectable(true) }) }
    private fun button(label: String, action: () -> Unit) {
        content.addView(Button(this).apply { text = label; setOnClickListener { action() } })
    }

    private fun clearContent() {
        content = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        body.replace(content)
    }

    private fun events() {
        val ids = queue.eventIds()
        show {
            clearContent()
            status.text = "사건 ${ids.size}건"
            button("새로고침") { work { events() } }
            for (id in ids) button(id) { work { attempts(id) } }
        }
    }

    private fun attempts(eventId: String) {
        val rows = db.recordsForEvent(eventId)
        val notes = db.sessionEventsFor(eventId)
        val replay = queue.storedBody(eventId)?.let { runCatching { AnalysisRequests.isReplay(it) }.getOrDefault(false) } == true
        show {
            clearContent()
            status.text = "시도 ${rows.size}건"
            button("사건 목록") { work { events() } }
            text(eventId)
            for (row in rows) button("${row[1]} · ${row[0]}") { work { detail(eventId, row[0]!!, replay) } }
            for (note in notes) text(note.joinToString(" · ") { it ?: "-" })
            controls(eventId, null, replay)
        }
    }

    private fun detail(eventId: String, requestId: String, replay: Boolean) {
        // schema 사본은 시작 검사를 통과한 세션의 것만 쓴다. 세션이 꺼져 있으면 바이트 대조와 판 판별까지만 한다.
        val opened = Screen.open(db, requestId, replay, (session as? S1Session.Enabled)?.recordSchemas) { S1Clock.format(Instant.now()) }
        val receipts = opened.receipts
        val v = opened.view
        show {
            clearContent()
            status.text = "${v.state.explanation} · ${v.state.storage} · ${v.state.code ?: ""} ${v.state.stage ?: ""}"
            button("시도 목록") { work { attempts(eventId) } }
            v.state.e01Note?.let { text(it) }
            for (s in v.statements) text("${s["section"]}: ${s["text"]}\n근거: ${s["evidence"]}\n한계: ${s["limitations"]}")
            text("조회 근거")
            for (e in v.evidence) text(e.entries.joinToString(" · ") { "${it.key}=${it.value}" })
            for ((k, value) in v.fields) text("$k: $value")
            text("영수증 이력 · sequence 순서")
            for (r in receipts) text("${r.sequence} · ${r.operation} · ${r.result} · ${r.errorCode ?: "-"}\n${r.artifactSha256 ?: "-"} · ${r.eventSource ?: "-"}")
            controls(eventId, requestId, replay)
        }
    }

    private fun controls(eventId: String, parent: String?, replay: Boolean) {
        val s = session
        if (s is S1Session.Disabled) { text("설명 차단 · ${s.code} · ${s.stage} · ${s.detail}"); return }
        if (s !is S1Session.Enabled || !replay) { text("설명 차단 · 합성 재생 사건만 분석할 수 있습니다"); return }
        val ids = s.stubs.presets.map { (it["preset_id"] as JStr).value }
        val options = Spinner(this).apply { adapter = ArrayAdapter(this@ProbeAnalysisScreen, android.R.layout.simple_spinner_dropdown_item, ids + "직접 입력") }
        content.addView(options)
        val cells = RequestCheck.CONTEXT.associateWith { k ->
            EditText(this).apply { hint = "$k (직접 입력 · 빈 칸은 unknown)"; content.addView(this) }
        }
        val cancel = AtomicBoolean(false)
        button(if (parent == null) "분석" else "다시 시도") {
            val choice = if (options.selectedItemPosition < ids.size) ContextChoice.Preset(ids[options.selectedItemPosition])
                else Screen.directContext(cells.mapValues { it.value.text.toString() })
            cancel.set(false)
            clearContent()
            status.text = "설명 처리 중 · ${Screen.SAVING}"
            button("취소") { cancel.set(true) }
            work {
                val input = AnalysisRequests.fresh(eventId, choice, parent, queue::storedBody)
                val outcome = S1Pipeline.run(input, PipelineEnv(s, db, { S1Clock.format(Instant.now()) }, platform(), "app_process",
                    S1Pipeline.REPLAY_SOURCE, { filesDir.usableSpace }, CancelToken { cancel.get() || cancelled.get() }))
                if (outcome is AnalysisOutcome.Diagnostic) {
                    db.sessionEvent("SYN-manual", eventId, "diagnostic", outcome.code, outcome.stage, outcome.detail, S1Clock.format(Instant.now()))
                    show {
                        status.text = "설명 차단 · ${outcome.code} · ${outcome.stage} · ${Screen.NOT_STORED}"
                        clearContent()
                        button("시도 목록") { work { attempts(eventId) } }
                    }
                } else detail(eventId, outcome.requestId, true)
            }
        }
    }

    override fun onDestroy() {
        cancelled.set(true)
        // 앞서 들어간 작업이 끝난 뒤 닫는다. 화면 종료는 분석 스레드를 기다리지 않는다.
        io.execute { closeStorage {
            try { if (::queue.isInitialized) queue.close() }
            finally { if (::db.isInitialized) db.close() }
        } }
        io.shutdown()
        super.onDestroy()
    }

    companion object {
        fun platform(): String = if (Build.FINGERPRINT.contains("generic") || Build.HARDWARE.contains("ranchu") ||
            Build.HARDWARE.contains("goldfish")) "android_emulator" else "android_device"
    }
}

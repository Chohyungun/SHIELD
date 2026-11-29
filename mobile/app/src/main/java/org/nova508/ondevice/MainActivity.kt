package org.nova508.ondevice

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.os.SystemClock
import android.view.Choreographer
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.core.content.ContextCompat
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.input.CameraSource
import org.nova508.ondevice.input.FrameSource
import org.nova508.ondevice.input.ImageFolderSource
import org.nova508.ondevice.input.VideoFileSource
import org.nova508.ondevice.session.SessionConfig
import org.nova508.ondevice.session.SessionRunner
import org.nova508.ondevice.session.UiSink
import org.nova508.ondevice.ui.OverlayView
import org.nova508.ondevice.s1.app.Screen
import org.nova508.ondevice.s1.android.AnalysisActivity
import org.nova508.ondevice.s1.android.WindowContent
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * 측정 모드: 오버레이 + 상태 줄. 비행 모드(드론 탑재 · 지상 수동): 오버레이 끔, 최소 밝기, 상태 한 줄.
 * 스크립트 실행: adb shell am start -n org.nova508.ondevice/.MainActivity --es autostart true --es mode measure ...
 */
class MainActivity : ComponentActivity(), UiSink {
    private lateinit var status: TextView
    private lateinit var overlay: OverlayView
    private var runner: SessionRunner? = null
    private var pending: SessionConfig? = null
    private lateinit var s1Badge: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // 앱 전용 저장소 디렉터리는 앱이 먼저 만든다 — adb 가 먼저 만들면 소유자가 달라 앱이 못 읽는다(EACCES)
        getExternalFilesDir(null)?.let { root -> listOf("models", "inputs", "sessions").forEach { File(root, it).mkdirs() } }
        status = TextView(this).apply { textSize = 14f; text = "대기" }
        s1Badge = TextView(this).apply { textSize = 20f; text = Screen.BADGE + "\n" + Screen.REPLAY_NOTE; visibility = View.GONE }
        overlay = OverlayView(this)
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(Button(context).apply { text = "측정(파일)"; setOnClickListener { start(SessionConfig()) } })
            addView(Button(context).apply {
                text = "운용(카메라)"
                setOnClickListener { start(SessionConfig(mode = "flight", input = "camera", dataOrigin = "own_capture")) }
            })
            addView(Button(context).apply { text = "정지"; setOnClickListener { runner?.stop() } })
        }
        WindowContent.install(this, LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(bar)
            addView(LinearLayout(context).apply {
                addView(Button(context).apply { text = "합성 재생"; setOnClickListener {
                    start(SessionConfig(detector = "replay", s1Analysis = true, pacing = "realtime"))
                } })
                addView(Button(context).apply { text = "분석 기록"; setOnClickListener { startActivity(Intent(this@MainActivity, AnalysisActivity::class.java)) } })
            })
            addView(s1Badge)
            addView(status)
            addView(this@MainActivity.overlay, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        })
        handle(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handle(intent)
    }

    private fun handle(i: Intent) {
        if (i.getStringExtra("autostart") == "true") {
            runCatching { SessionConfig.fromIntent(i) }
                .onSuccess { start(it) }
                .onFailure { status("설정 오류: ${it.message}") }
        }
    }

    private fun start(cfg: SessionConfig) {
        if (runner != null) { status("이미 실행 중"); return }
        if (cfg.input == "camera" &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            pending = cfg
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
            return
        }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val lp = window.attributes
        lp.screenBrightness = if (cfg.mode == "flight") 0.01f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        window.attributes = lp
        overlay.visibility = if (cfg.overlay) View.VISIBLE else View.GONE
        s1Badge.visibility = if (cfg.detector == "replay") View.VISIBLE else View.GONE

        val root = getExternalFilesDir(null)!!
        val factory: () -> FrameSource = when (cfg.input) {
            "file_video" -> { -> VideoFileSource(File(root, "inputs/${cfg.inputPath}"), cfg.loop) }
            "file_images" -> { -> ImageFolderSource(File(root, "inputs/${cfg.inputPath}"), cfg.loop) }
            else -> { ->
                // CameraX 바인딩은 메인 스레드에서 — 실행기 스레드는 바인딩이 끝날 때까지 기다린다
                val latch = CountDownLatch(1)
                lateinit var cam: CameraSource
                runOnUiThread {
                    cam = CameraSource(this, this, airborne = cfg.capture == "airborne")
                    cam.start { latch.countDown() }
                }
                latch.await(10, TimeUnit.SECONDS)
                cam
            }
        }
        val r = SessionRunner(applicationContext, cfg, factory, this)
        runner = r
        Thread({
            r.run()
            runOnUiThread {
                runner = null
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
        }, "session-runner").start()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val cfg = pending ?: return
        pending = null
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) start(cfg) else status("카메라 권한 거부")
    }

    override fun show(bitmap: Bitmap, detections: List<Detection>, onDisplayed: (Long) -> Unit) {
        runOnUiThread {
            overlay.show(bitmap, detections)
            Choreographer.getInstance().postFrameCallback { onDisplayed(SystemClock.elapsedRealtimeNanos()) }
        }
    }

    override fun status(text: String) {
        runOnUiThread { status.text = text }
    }
}

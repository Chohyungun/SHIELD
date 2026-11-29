package org.nova508.ondevice.s1.android

import android.app.Activity
import android.os.Bundle
import android.widget.LinearLayout
import android.widget.TextView
import org.json.JSONObject
import org.nova508.ondevice.inference.S1ReplayDetector
import org.nova508.ondevice.s1.app.*
import org.nova508.ondevice.s1.explain.CancelToken
import java.io.File
import java.time.Instant
import java.util.concurrent.atomic.AtomicBoolean

/** debug 소스 집합에서만 등록되는 자체점검 진입점. Android 의존성 추가 없이 앱 프로세스에서 실행한다. */
class SelfCheckActivity : Activity() {
    private val cancelled = AtomicBoolean(false)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val body = ScreenContent(this)
        fun display(text: String) = body.replace(TextView(this).apply { textSize = 16f; this.text = text })
        display("[합성] 자체점검 중")
        WindowContent.install(this, LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(TextView(context).apply { textSize = 20f; text = Screen.BADGE })
            addView(body, LinearLayout.LayoutParams(-1, 0, 1f))
        })
        Thread({
            val report = try {
                val source = AndroidAssets(assets)
                when (val session = S1SessionCheck.run(source)) {
                    is S1Session.Disabled -> JSONObject().put("enabled", false).put("code", session.code).put("stage", session.stage)
                    is S1Session.Enabled -> {
                        val db = AnalysisDb(applicationContext, BlobFiles(File(filesDir, "s1/selfcheck/blobs")), "s1_selfcheck.db")
                        try {
                            db.abandonReserved()
                            S1SelfCheck.run(session, S1ReplayDetector.load(source), db, { S1Clock.format(Instant.now()) },
                                AnalysisActivity.platform(), { filesDir.usableSpace }, CancelToken { cancelled.get() })
                        } finally { db.close() }
                    }
                }
            } catch (e: Exception) {
                JSONObject().put("enabled", false).put("code", "S1C_SELFCHECK").put("detail", e.javaClass.simpleName)
            }
            val dir = File(filesDir, "s1/selfcheck").apply { mkdirs() }
            runCatching { File(dir, "result.json").writeText(report.toString(1)) }
            runOnUiThread { if (!cancelled.get()) display(report.toString(1)) }
        }, "s1-selfcheck").start()
    }
    override fun onDestroy() { cancelled.set(true); super.onDestroy() }
}

package org.nova508.ondevice.demo

import org.nova508.ondevice.demo.delivery.DemoEventChoice
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.model.ClassMaps
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** 화면에 보이는 값의 계산만 모았다. 안드로이드 화면 클래스에 기대지 않아 호스트 단위시험으로 고정한다. */

/** 세션 실행기가 넘기는 상태 글을 읽는다. 모양이 다르면 추측하지 않고 원문을 그대로 둔다. */
sealed interface DemoStatus {
    data class Progress(val phase: String, val processed: Long, val tempC: Double?, val batteryPct: Int?) : DemoStatus
    data class Ended(val reason: String, val processed: Long, val session: String) : DemoStatus
    data class Note(val text: String) : DemoStatus

    companion object {
        private val progress = Regex("""^\S+ (\S+) 처리 (\d+) · 큐 \d+ · 온도 (\S+) · 배터리 (\S+)%$""")
        private val ended = Regex("""^끝: (\S+) · 처리 (\d+) · 세션 (\S+)$""")

        fun parse(text: String): DemoStatus {
            progress.matchEntire(text)?.destructured?.let { (phase, n, temp, battery) ->
                val count = n.toLongOrNull() ?: return Note(text)
                return Progress(phase, count, temp.toDoubleOrNull(), battery.toIntOrNull())
            }
            ended.matchEntire(text)?.destructured?.let { (reason, n, session) ->
                val count = n.toLongOrNull() ?: return Note(text)
                return Ended(reason, count, session)
            }
            return Note(text)
        }
    }
}

object DemoFormat {
    const val NONE = "–"

    fun elapsed(ms: Long): String {
        val s = max(0L, ms) / 1000
        val h = s / 3600
        val m = s % 3600 / 60
        val sec = s % 60
        return if (h > 0) "%d:%02d:%02d".format(Locale.US, h, m, sec) else "%02d:%02d".format(Locale.US, m, sec)
    }

    fun count(n: Long): String = "%,d".format(Locale.US, n)
    fun temp(c: Double?): String = if (c == null) NONE else "%.1f°".format(Locale.US, c)
    fun battery(pct: Int?): String = if (pct == null) NONE else "$pct%"
    fun fps(v: Double?): String = if (v == null) NONE else v.roundToInt().toString()
    fun score(s: Double): String = (min(1.0, max(0.0, s)) * 100).roundToInt().toString()

    fun endReason(code: String): String = when (code) {
        "user_stop" -> "정지"
        "completed" -> "완료"
        "safety_stop" -> "보호 정지"
        "budget_stop" -> "한도 도달"
        else -> code
    }

    /** 상자 옆에 붙이는 이름. 등록된 스크래치 한 분류 맵만 결함 이름으로 부른다. */
    fun label(classMapVersion: String?): String =
        if (classMapVersion == ClassMaps.E01_SCRATCH_NC1_V1.version) "긁힘" else "검출"
}

/** 처리 수가 늘어나는 속도(초당 프레임). 화면에 보이는 근삿값이며 측정값으로 쓰지 않는다. */
class FpsMeter(private val weight: Double = 0.3) {
    private var lastCount = -1L
    private var lastMs = 0L
    private var value: Double? = null

    fun reset() { lastCount = -1L; lastMs = 0L; value = null }

    fun update(processed: Long, nowMs: Long): Double? {
        if (lastCount < 0 || processed < lastCount) {
            reset()
            lastCount = processed
            lastMs = nowMs
            return null
        }
        if (processed == lastCount || nowMs <= lastMs) return value
        val now = (processed - lastCount) * 1000.0 / (nowMs - lastMs)
        value = value?.let { it * (1 - weight) + now * weight } ?: now
        lastCount = processed
        lastMs = nowMs
        return value
    }
}

/** 프레임을 자르지 않고 화면 영역 가운데에 비율대로 맞춘다. 좌표는 화면 픽셀이다. */
data class Fit(val scale: Float, val left: Float, val top: Float, val width: Float, val height: Float) {
    data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float)

    /** 원본 픽셀 xywh 검출을 화면 좌표로 옮긴다. 프레임 밖으로 나간 부분은 가장자리에서 자른다. */
    fun box(d: Detection): Box {
        fun x(v: Double) = min(left + width, max(left, left + (v * scale).toFloat()))
        fun y(v: Double) = min(top + height, max(top, top + (v * scale).toFloat()))
        return Box(x(d.x), y(d.y), x(d.x + d.w), y(d.y + d.h))
    }

    companion object {
        fun of(frameW: Int, frameH: Int, viewW: Int, viewH: Int): Fit? {
            if (frameW <= 0 || frameH <= 0 || viewW <= 0 || viewH <= 0) return null
            val scale = min(viewW.toFloat() / frameW, viewH.toFloat() / frameH)
            val w = frameW * scale
            val h = frameH * scale
            return Fit(scale, (viewW - w) / 2f, (viewH - h) / 2f, w, h)
        }
    }
}

/** 상자가 한 화면에 많으면 이름표가 서로 덮인다. 상자는 모두 그리고 이름표는 점수 높은 몇 개에만 붙인다. */
object BoxLabels {
    const val MAX = 6
    /** 이보다 많으면 상자 선을 가늘게 그린다. */
    const val CROWDED = 12

    /** 이름표를 붙일 검출의 자리. 점수가 같으면 앞선 것이 먼저다. */
    fun pick(scores: List<Double>, max: Int = MAX): List<Int> =
        scores.indices.sortedWith(compareByDescending<Int> { scores[it] }.thenBy { it }).take(max.coerceAtLeast(0))
}

/** 전송 판의 사건 한 줄. 검출이 없다는 사실만 적고 결함이 없다고 말하지 않는다. */
object DemoEventLabel {
    fun title(c: DemoEventChoice): String = when {
        c.integrityIssue -> "본문 변경으로 격리"
        c.detections > 0 && c.held -> "검출 ${c.detections}, 보류"
        c.detections > 0 -> "검출 ${c.detections}"
        c.held -> "보류"
        else -> "검출 없음"
    }

    fun detail(c: DemoEventChoice): String = c.id.take(8)

    fun heading(count: Int, ownCapture: Boolean): String = when {
        count <= 0 -> "보낼 사건이 없습니다"
        ownCapture -> "직접 촬영 사건 ${count}건"
        else -> "합성 사건 ${count}건"
    }
}

package org.nova508.ondevice.demo

import android.os.PowerManager
import org.json.JSONObject
import org.nova508.ondevice.BuildConfig
import org.nova508.ondevice.demo.delivery.DemoEventChoice
import org.nova508.ondevice.inference.NmsProfile
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.input.FrameSource
import org.nova508.ondevice.model.ClassMap
import org.nova508.ondevice.model.ClassMaps
import org.nova508.ondevice.session.sessionStopReason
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
    const val PHONE_GPU = "폰 GPU 가속"

    fun chip(label: String, checked: Boolean) = "$label ${if (checked) "켜짐" else "꺼짐"}"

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
    fun score(s: Double): String = "${(min(1.0, max(0.0, s)) * 100).roundToInt()}%"
    fun inferenceMs(ms: Double?): String = if (ms == null) NONE else "%.1f".format(Locale.US, ms)
    fun frameSummary(onScreen: Int?, detected: Long, processed: Long): String {
        val current = onScreen?.let { "${count(it.toLong())}개" } ?: NONE
        return "지금 화면 $current\n검출된 프레임 ${count(detected)} / 처리 ${count(processed)}"
    }

    fun endReason(code: String): String = when (code) {
        "user_stop" -> "정지"
        "completed" -> "완료"
        "safety_stop" -> "보호 정지"
        "budget_stop" -> "한도 도달"
        "error" -> "실행 오류"
        else -> code
    }

}

internal object DemoThermal {
    const val STOP_STATUS = PowerManager.THERMAL_STATUS_CRITICAL
    const val START_BLOCKED = "폰이 뜨겁습니다. 식힌 뒤 다시 시작하세요"

    fun blocksStart(sample: JSONObject): Boolean =
        sessionStopReason(false, sample, 0.0, 0.0, STOP_STATUS) == "safety_stop"

    fun warning(sample: JSONObject): String? =
        if (sample.optInt("thermal_status") >= PowerManager.THERMAL_STATUS_SEVERE)
            "폰 발열 높음 — 잠시 쉬었다 찍기" else null

    fun stopDetail(sample: JSONObject): String {
        val status = sample.optInt("thermal_status")
        return if (status >= STOP_STATUS) "보호 정지: 폰 발열(단계 $status)"
        else "보호 정지: 배터리 온도 ${DemoFormat.temp(sample.optDouble("battery_temp_c"))}C"
    }
}

internal enum class DemoDetectionStyle(val label: String, val color: Int) {
    SCRATCH("긁힘", DemoPalette.ACCENT),
    FLAKING("도막떨어짐", DemoPalette.FLAKING),
    GENERIC("검출", DemoPalette.ACCENT);
}

internal class DemoDetectionTypes(map: ClassMap? = null) {
    private val styles = map?.categoryIds.orEmpty().map {
        when (it) {
            302 -> DemoDetectionStyle.SCRATCH
            303 -> DemoDetectionStyle.FLAKING
            else -> DemoDetectionStyle.GENERIC
        }
    }
    val hasBreakdown = map?.version == ClassMaps.E02_SCRATCH_FLAKING_NC2_V1.version

    fun style(index: Int) = styles.getOrNull(index) ?: DemoDetectionStyle.GENERIC

    /** 현재 표시 기준을 통과한 한 프레임의 검출을 센다. 프레임 사이에서 누적하지 않는다. */
    fun summary(visible: List<Detection>): String? {
        if (!hasBreakdown) return null
        val counts = IntArray(styles.size)
        for (detection in visible) {
            val index = detection.classIndex
            if (index in counts.indices) counts[index]++
        }
        return styles.indices.joinToString(" · ") { index ->
            "${styles[index].label} ${DemoFormat.count(counts[index].toLong())}개"
        }
    }
}

internal fun packagedNmsProfile(): NmsProfile? = if (BuildConfig.NMS_MODE.isEmpty()) null else
    NmsProfile(BuildConfig.NMS_MODE, BuildConfig.NMS_IOU_PERCENT, BuildConfig.NMS_FLOOR_PERCENT)

internal data class DemoDisplayThreshold(val percent: Int) {
    fun includes(score: Double): Boolean = score.toFloat() >= percent / 100f
    fun visible(detections: List<Detection>) = detections.filter { includes(it.score) }

    companion object {
        val TWENTY_FIVE = DemoDisplayThreshold(25)
        val FIFTY = DemoDisplayThreshold(50)
        val SEVENTY = DemoDisplayThreshold(70)
        val DEFAULT = DemoDisplayThreshold(BuildConfig.DEFAULT_DISPLAY_THRESHOLD_PERCENT)
        val options = listOf(TWENTY_FIVE, FIFTY, SEVENTY, DEFAULT).distinct().sortedBy { it.percent }
        fun fromStored(percent: Int) = options.firstOrNull { it.percent == percent } ?: DEFAULT
    }
}

internal class DemoDisplaySettings(private val read: () -> Int, private val write: (Int) -> Unit) {
    var threshold: DemoDisplayThreshold
        get() = DemoDisplayThreshold.fromStored(read())
        set(value) = write(value.percent)

    /** 실행기는 시작 때 header.input, 종료 때 footer.input_final에 현재 설정을 기록한다. */
    fun recordThreshold(source: FrameSource, live: String = "", fixed: DemoDisplayThreshold? = null): FrameSource = object : FrameSource by source {
        override fun info(): JSONObject = source.info().put("display_threshold_percent", (fixed ?: threshold).percent).also {
            if (live.isNotEmpty()) it.put("display_persistence", DisplayPersistence.metadata(live == "2of3"))
        }
    }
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
    data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float) {
        fun overlaps(other: Box): Boolean =
            left < other.right && right > other.left && top < other.bottom && bottom > other.top
    }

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

    fun place(box: Fit.Box, frame: Fit.Box, width: Float, height: Float, gap: Float,
              occupied: List<Fit.Box>): Fit.Box? {
        if (width > frame.right - frame.left || height > frame.bottom - frame.top) return null
        val left = box.left.coerceIn(frame.left, frame.right - width)
        fun at(top: Float) = Fit.Box(left, top, left + width, top + height)
        val above = at(box.top - height)
        if (above.top >= frame.top && occupied.none(above::overlaps)) return above
        var inside = at(box.top)
        val lastTop = max(box.top, box.bottom - height)
        while (inside.top <= lastTop && inside.bottom <= frame.bottom) {
            val blocking = occupied.filter(inside::overlaps).maxOfOrNull { it.bottom } ?: return inside
            inside = at(blocking + gap)
        }
        return null
    }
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

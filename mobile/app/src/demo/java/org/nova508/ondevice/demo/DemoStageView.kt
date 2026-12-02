package org.nova508.ondevice.demo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.os.SystemClock
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import android.util.TypedValue
import android.view.View
import org.nova508.ondevice.inference.Detection

/**
 * 시연 화면의 가운데 영역. 마지막 분석 프레임을 자르지 않고 맞춰 그리고 그 위에 검출 상자, 상태 표,
 * 주장 범위 한 줄과 경과 · fps · 온도 · 배터리 · 추론 시간을 얹는다. 글자도 여기서 직접 그리므로 프레임마다
 * 값이 바뀌어도 화면 구조(접근성 트리)는 조용하다.
 */
class DemoStageView(context: Context) : View(context) {
    /** tag: 왼쪽 위 상태 표. title · detail: 프레임이 없을 때 가운데 안내. notice: 항상 보이는 주장 범위 한 줄. */
    data class Text(val tag: String, val live: Boolean = false, val title: String = "", val detail: String = "",
        val notice: String = "")

    private val metrics = resources.displayMetrics
    private fun dp(v: Float) = v * metrics.density
    private fun sp(v: Float) = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, metrics)

    private val white = Color.WHITE
    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = dp(3f); color = DemoPalette.ACCENT
    }
    private val boxHalo = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; color = white }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val tagPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = white; textSize = sp(13f); typeface = Typeface.DEFAULT_BOLD
    }
    private val titlePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = white; textSize = sp(20f); typeface = Typeface.DEFAULT_BOLD
    }
    private val detailPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xB3FFFFFF.toInt(); textSize = sp(14f) }
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = white; textSize = sp(13f) }
    private val noticePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xD9FFFFFF.toInt(); textSize = sp(12f) }
    private val numberPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = white; textSize = sp(24f)
        typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)
        fontFeatureSettings = "tnum"
    }
    private val captionPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x99FFFFFF.toInt(); textSize = sp(11f) }
    private val scrimPaint = Paint()
    private val rect = RectF()

    private var text = Text("")
    private var frame: Bitmap? = null
    private var dets: List<Detection> = emptyList()
    private var labelled: List<Int> = emptyList()
    private var startMs: Long? = null
    private var frozenMs: Long? = null
    private var fps: Double? = null
    private var tempC: Double? = null
    private var batteryPct: Int? = null
    private var inferenceMs: Double? = null
    private var readouts = false
    private var titleLayout: StaticLayout? = null
    private var detailLayout: StaticLayout? = null
    private var thresholdNotice = ""
    private var thermalNotice: String? = null

    internal var detectionTypes = DemoDetectionTypes()

    val current: Text get() = text

    fun setText(value: Text) {
        text = value
        updateDescription()
        layoutMessage()
        invalidate()
    }

    fun setThresholdNotice(percent: Int) {
        thresholdNotice = "$percent% 이상 표시"
        updateDescription()
        invalidate()
    }

    fun setThermalNotice(value: String?) {
        if (thermalNotice == value) return
        thermalNotice = value
        updateDescription()
        invalidate()
    }

    private fun updateDescription() {
        contentDescription = listOfNotNull(text.tag, text.title, text.detail, thresholdNotice, thermalNotice)
            .filter { it.isNotBlank() }.joinToString(". ")
    }

    fun show(bitmap: Bitmap, detections: List<Detection>) {
        frame = bitmap
        setDetections(detections)
    }

    fun setDetections(detections: List<Detection>) {
        dets = detections
        labelled = BoxLabels.pick(detections.map { it.score })
        invalidate()
    }

    fun clearFrame() {
        frame = null
        dets = emptyList()
        labelled = emptyList()
        invalidate()
    }

    /** 경과 시간: 시작 시각(기기 단조 시계)에서 세거나, 끝난 뒤에는 멈춘 값을 보인다. 둘 다 없으면 비운다. */
    fun clock(startedAtMs: Long?, stoppedAfterMs: Long?) {
        startMs = startedAtMs
        frozenMs = stoppedAfterMs
        invalidate()
    }

    fun readouts(visible: Boolean, fpsValue: Double? = null, temp: Double? = null, battery: Int? = null,
                 modelMs: Double? = null) {
        readouts = visible
        fps = fpsValue
        tempC = temp
        batteryPct = battery
        inferenceMs = modelMs
        updateScrim()
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        updateScrim()
        layoutMessage()
    }

    private fun scrimHeight() = dp(if (readouts) 148f else 64f)

    private fun updateScrim() {
        if (height <= 0) return
        val top = height - scrimHeight()
        scrimPaint.shader = LinearGradient(0f, top, 0f, height.toFloat(),
            DemoPalette.INK and 0x00FFFFFF, (DemoPalette.INK and 0x00FFFFFF) or 0xE6000000.toInt(), Shader.TileMode.CLAMP)
    }

    private fun layoutMessage() {
        val room = (width - dp(64f)).toInt()
        if (room <= 0) { titleLayout = null; detailLayout = null; return }
        fun centered(value: String, paint: TextPaint) = if (value.isBlank()) null else
            StaticLayout.Builder.obtain(value, 0, value.length, paint, room)
                .setAlignment(Layout.Alignment.ALIGN_CENTER).setLineSpacing(dp(3f), 1f).build()
        titleLayout = centered(text.title, titlePaint)
        detailLayout = centered(text.detail, detailPaint)
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(DemoPalette.INK)
        val shown = frame?.takeUnless { it.isRecycled }
        val fit = shown?.let { Fit.of(it.width, it.height, width, height) }
        if (shown != null && fit != null) {
            rect.set(fit.left, fit.top, fit.left + fit.width, fit.top + fit.height)
            canvas.drawBitmap(shown, null, rect, bitmapPaint)
            boxPaint.strokeWidth = dp(if (dets.size > BoxLabels.CROWDED) 1.5f else 3f)
            boxHalo.strokeWidth = boxPaint.strokeWidth + dp(2f)
            for (d in dets) {
                val box = fit.box(d)
                if (detectionTypes.hasBreakdown) canvas.drawRect(box.left, box.top, box.right, box.bottom, boxHalo)
                boxPaint.color = detectionTypes.style(d.classIndex).color
                canvas.drawRect(box.left, box.top, box.right, box.bottom, boxPaint)
            }
            val occupied = mutableListOf<Fit.Box>()
            if (text.tag.isNotBlank()) occupied.add(tagBounds())
            for (i in labelled) drawLabel(canvas, fit, dets[i], occupied)
        } else drawMessage(canvas)
        canvas.drawRect(0f, height - scrimHeight(), width.toFloat(), height.toFloat(), scrimPaint)
        drawTag(canvas)
        drawFooter(canvas, onFrame = shown != null && fit != null)
    }

    private fun drawLabel(canvas: Canvas, fit: Fit, d: Detection, occupied: MutableList<Fit.Box>) {
        val box = fit.box(d)
        val style = detectionTypes.style(d.classIndex)
        val label = "${style.label} ${DemoFormat.score(d.score)}"
        val padX = dp(7f)
        val h = dp(24f)
        val w = tagPaint.measureText(label) + padX * 2
        val frame = Fit.Box(fit.left, fit.top, fit.left + fit.width, fit.top + fit.height)
        val labelBox = BoxLabels.place(box, frame, w, h, dp(2f), occupied) ?: return
        occupied.add(labelBox)
        fillPaint.color = style.color
        canvas.drawRect(labelBox.left, labelBox.top, labelBox.right, labelBox.bottom, fillPaint)
        canvas.drawText(label, labelBox.left + padX, labelBox.top + h / 2 - (tagPaint.ascent() + tagPaint.descent()) / 2, tagPaint)
    }

    private fun tagBounds(): Fit.Box {
        val dot = if (text.live) dp(13f) else 0f
        val w = tagPaint.measureText(text.tag) + dp(20f) + dot
        val left = dp(16f)
        val top = dp(16f)
        return Fit.Box(left, top, left + w, top + dp(28f))
    }

    private fun drawTag(canvas: Canvas) {
        if (text.tag.isBlank()) return
        val padX = dp(10f)
        val h = dp(28f)
        val dot = if (text.live) dp(13f) else 0f
        val bounds = tagBounds()
        val left = bounds.left
        val top = bounds.top
        fillPaint.color = if (text.live) DemoPalette.ACCENT else 0x33FFFFFF
        rect.set(left, top, bounds.right, bounds.bottom)
        canvas.drawRoundRect(rect, dp(4f), dp(4f), fillPaint)
        if (text.live) {
            fillPaint.color = white
            canvas.drawCircle(left + padX + dp(3.5f), top + h / 2, dp(3.5f), fillPaint)
        }
        canvas.drawText(text.tag, left + padX + dot, top + h / 2 - (tagPaint.ascent() + tagPaint.descent()) / 2, tagPaint)
    }

    private fun drawMessage(canvas: Canvas) {
        val title = titleLayout
        val detail = detailLayout
        val gap = if (title != null && detail != null) dp(10f) else 0f
        val total = (title?.height ?: 0) + (detail?.height ?: 0) + gap
        var y = (height - scrimHeight()) * 0.5f - total / 2
        val x = dp(32f)
        title?.let {
            canvas.save(); canvas.translate(x, y); it.draw(canvas); canvas.restore()
            y += it.height + gap
        }
        detail?.let { canvas.save(); canvas.translate(x, y); it.draw(canvas); canvas.restore() }
    }

    private fun drawFooter(canvas: Canvas, onFrame: Boolean) {
        val left = dp(16f)
        val bottom = height - dp(14f)
        var noticeBase = bottom - dp(2f)
        if (readouts) {
            val captionBase = bottom
            val numberBase = captionBase - dp(18f)
            val elapsed = frozenMs ?: startMs?.let { SystemClock.elapsedRealtime() - it }
            val values = arrayOf(elapsed?.let(DemoFormat::elapsed) ?: DemoFormat.NONE, DemoFormat.fps(fps),
                DemoFormat.temp(tempC), DemoFormat.battery(batteryPct), DemoFormat.inferenceMs(inferenceMs))
            val step = (width - left * 2) / values.size
            for (i in values.indices) {
                val x = left + step * i
                val room = (step - dp(4f)).coerceAtLeast(1f)
                numberPaint.textScaleX = (room / numberPaint.measureText(values[i])).coerceAtMost(1f)
                canvas.drawText(values[i], x, numberBase, numberPaint)
                numberPaint.textScaleX = 1f
                canvas.drawText(CAPTIONS[i], x, captionBase, captionPaint)
            }
            noticeBase = numberBase - dp(36f)
        }
        canvas.drawText(thresholdNotice, left, noticeBase, noticePaint)
        if (text.notice.isNotBlank()) canvas.drawText(text.notice, left, noticeBase - dp(17f), noticePaint)
        var detailBase = noticeBase - dp(37f)
        thermalNotice?.let {
            canvas.drawText(it, left, detailBase, linePaint)
            detailBase -= dp(18f)
        }
        if (onFrame && text.detail.isNotBlank()) canvas.drawText(text.detail, left, detailBase, linePaint)
    }

    private companion object {
        val CAPTIONS = arrayOf("경과", "fps", "온도", "배터리", "추론 ms")
    }
}

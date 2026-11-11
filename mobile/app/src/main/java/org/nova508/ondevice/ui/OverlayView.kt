package org.nova508.ondevice.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import org.nova508.ondevice.inference.Detection

/** 측정 모드 화면: 마지막 분석 프레임 + 검출 상자(원본 픽셀 좌표를 화면에 맞춰 축소). */
class OverlayView(context: Context) : View(context) {
    private var frame: Bitmap? = null
    private var dets: List<Detection> = emptyList()
    private val box = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 4f; color = Color.YELLOW }
    private val text = Paint().apply { color = Color.YELLOW; textSize = 32f }

    fun show(bitmap: Bitmap, detections: List<Detection>) {
        frame = bitmap
        dets = detections
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val f = frame ?: return
        val s = minOf(width.toFloat() / f.width, height.toFloat() / f.height)
        val dst = RectF(0f, 0f, f.width * s, f.height * s)
        canvas.drawBitmap(f, null, dst, null)
        for (d in dets) {
            val r = RectF((d.x * s).toFloat(), (d.y * s).toFloat(), ((d.x + d.w) * s).toFloat(), ((d.y + d.h) * s).toFloat())
            canvas.drawRect(r, box)
            canvas.drawText("${d.classIndex} %.2f".format(d.score), r.left, r.top - 6f, text)
        }
    }
}

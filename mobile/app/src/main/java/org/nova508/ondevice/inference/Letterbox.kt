package org.nova508.ondevice.inference

import kotlin.math.min

/**
 * export/nms.py 와 같은 letterbox 규칙. 반올림은 half-to-even(Math.rint = Python round).
 * r = min(W/w, H/h), 새 크기 = rint(w·r), rint(h·r), 왼쪽 · 위 패딩 = rint(d − 0.1).
 */
data class Letterbox(val r: Double, val newW: Int, val newH: Int, val left: Int, val top: Int) {

    /** 입력(레터박스) 픽셀 xyxy → 원본 픽셀 xyxy, 원본 [0,w]×[0,h] 로 자른다. */
    fun unletterbox(x0: Double, y0: Double, x1: Double, y1: Double, srcW: Int, srcH: Int): DoubleArray =
        doubleArrayOf(
            ((x0 - left) / r).coerceIn(0.0, srcW.toDouble()),
            ((y0 - top) / r).coerceIn(0.0, srcH.toDouble()),
            ((x1 - left) / r).coerceIn(0.0, srcW.toDouble()),
            ((y1 - top) / r).coerceIn(0.0, srcH.toDouble()),
        )

    companion object {
        fun of(srcW: Int, srcH: Int, dstW: Int, dstH: Int): Letterbox {
            val r = min(dstW.toDouble() / srcW, dstH.toDouble() / srcH)
            val newW = Math.rint(srcW * r).toInt()
            val newH = Math.rint(srcH * r).toInt()
            val dw = (dstW - newW) / 2.0
            val dh = (dstH - newH) / 2.0
            return Letterbox(r, newW, newH, Math.rint(dw - 0.1).toInt(), Math.rint(dh - 0.1).toInt())
        }
    }
}

/**
 * 크기를 바꾼(newW×newH) ARGB 픽셀을 dst 캔버스에 놓고 NHWC float [0,1] 입력으로 채운다.
 * 빈 곳은 114/255(입력 계약). 리사이즈 자체는 런타임에서 Bitmap 쌍선형으로 한다.
 */
object InputFiller {
    const val PAD = 114f / 255f

    fun fillNhwc(scaledArgb: IntArray, lb: Letterbox, dstW: Int, dstH: Int, out: FloatArray) {
        require(out.size == dstW * dstH * 3) { "out size ${out.size} != ${dstW * dstH * 3}" }
        require(scaledArgb.size == lb.newW * lb.newH) { "pixels ${scaledArgb.size} != ${lb.newW}x${lb.newH}" }
        out.fill(PAD)
        for (y in 0 until lb.newH) {
            val dy = y + lb.top
            if (dy < 0 || dy >= dstH) continue
            for (x in 0 until lb.newW) {
                val dx = x + lb.left
                if (dx < 0 || dx >= dstW) continue
                val p = scaledArgb[y * lb.newW + x]
                val o = (dy * dstW + dx) * 3
                out[o] = ((p shr 16) and 0xFF) / 255f
                out[o + 1] = ((p shr 8) and 0xFF) / 255f
                out[o + 2] = (p and 0xFF) / 255f
            }
        }
    }
}

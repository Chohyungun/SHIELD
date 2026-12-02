package org.nova508.ondevice.inference

import kotlin.math.max
import kotlin.math.min

/**
 * letterbox(model_io v0.1 §3 · §4, 기하 골든 v0.1). export/nms.py 와 같은 식 · 같은 binary64 연산 순서.
 * - r = min(W/w, H/h)(참고값), 새 크기 = max(1, rint(n·r)) — rint 는 동점 짝수(Math.rint = Python round).
 * - 패딩 왼쪽 · 위 = ⌊(W − new_w)/2⌋, ⌊(H − new_h)/2⌋, 남는 1 px 은 오른쪽 · 아래.
 * - 역변환은 축별: x = (x_in − left)·w/new_w, y = (y_in − top)·h/new_h, 그다음 [0,w]×[0,h] 로 자른다.
 *   공통 r 로 나누지 않는다(4032×1816 → 640 에서 세로 배율이 10/63 이 아니라 36/227).
 * - w · h 는 EXIF 적용 프레임 크기다(§2, [Orientation]).
 */
data class Letterbox(
    val r: Double, val newW: Int, val newH: Int,
    val left: Int, val top: Int, val right: Int, val bottom: Int,
) {

    /** 입력(레터박스) 픽셀 xyxy → 원본 프레임 픽셀 xyxy(축별 역변환 뒤 [0,w]×[0,h] 로 자른다). */
    fun toFrame(xyxy: DoubleArray, srcW: Int, srcH: Int): DoubleArray {
        require(xyxy.size == 4) { "xyxy size ${xyxy.size}" }
        val w = srcW.toDouble()
        val h = srcH.toDouble()
        return doubleArrayOf(
            ((xyxy[0] - left) * srcW / newW).coerceIn(0.0, w),
            ((xyxy[1] - top) * srcH / newH).coerceIn(0.0, h),
            ((xyxy[2] - left) * srcW / newW).coerceIn(0.0, w),
            ((xyxy[3] - top) * srcH / newH).coerceIn(0.0, h),
        )
    }

    companion object {
        fun of(srcW: Int, srcH: Int, dstW: Int, dstH: Int): Letterbox {
            require(srcW > 0 && srcH > 0 && dstW > 0 && dstH > 0) { "sizes $srcW x $srcH -> $dstW x $dstH" }
            val r = min(dstW.toDouble() / srcW, dstH.toDouble() / srcH)
            val newW = max(1, Math.rint(srcW * r).toInt())
            val newH = max(1, Math.rint(srcH * r).toInt())
            val left = (dstW - newW) / 2
            val top = (dstH - newH) / 2
            return Letterbox(r, newW, newH, left, top, dstW - newW - left, dstH - newH - top)
        }
    }
}

/**
 * 크기를 바꾼(newW×newH) ARGB 픽셀을 dst 캔버스에 놓고 NHWC float [0,1] 입력으로 채운다.
 * 패딩은 `configs/train/model_io_v01.md` §3의 채움값 114를 255로 나눈 값이다.
 * 크기를 바꿀 때는 Android Bitmap의 쌍선형 보간을 쓴다.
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

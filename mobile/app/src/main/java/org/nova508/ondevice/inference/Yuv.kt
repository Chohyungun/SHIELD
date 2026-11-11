package org.nova508.ondevice.inference

/**
 * YUV_420_888(plane 별 rowStride · pixelStride) → ARGB. BT.601 계수, 16 비트 고정소수점(정수 연산).
 * fullRange=true: 카메라 · JPEG 계열(Y 0..255), false: 영상 계열(Y 16..235, UV 16..240).
 * 실수 연산판은 1008×454 에서 프레임당 ~100 ms 로 decode 단계를 부풀려(에뮬레이터 관측) 정수판으로 바꿨다.
 */
object Yuv {
    // full range: 1.402 · 0.344136 · 0.714136 · 1.772 (×65536)
    private val FULL = intArrayOf(65536, 91881, 22554, 46802, 116130)
    // limited range: Y 계수 255/219, 색차 계수 ×255/224
    private val LIMITED = intArrayOf(76310, 104597, 25675, 53279, 132201)

    fun toArgb(
        y: ByteArray, u: ByteArray, v: ByteArray, width: Int, height: Int,
        yRowStride: Int, uvRowStride: Int, uvPixelStride: Int, fullRange: Boolean, out: IntArray,
    ) {
        require(out.size >= width * height)
        val k = if (fullRange) FULL else LIMITED
        val yOff = if (fullRange) 0 else 16
        for (row in 0 until height) {
            val yBase = row * yRowStride
            val uvBase = (row shr 1) * uvRowStride
            val oBase = row * width
            for (col in 0 until width) {
                val yy = ((y[yBase + col].toInt() and 0xFF) - yOff) * k[0]
                val uvIndex = uvBase + (col shr 1) * uvPixelStride
                val uu = (u[uvIndex].toInt() and 0xFF) - 128
                val vv = (v[uvIndex].toInt() and 0xFF) - 128
                val r = clamp((yy + k[1] * vv + 32768) shr 16)
                val g = clamp((yy - k[2] * uu - k[3] * vv + 32768) shr 16)
                val b = clamp((yy + k[4] * uu + 32768) shr 16)
                out[oBase + col] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
    }

    private fun clamp(x: Int): Int = if (x < 0) 0 else if (x > 255) 255 else x
}

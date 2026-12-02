package org.nova508.ondevice.inference

/** 원본 픽셀 COCO xywh(좌상단 원점) 검출 하나. */
data class Detection(
    val anchorIndex: Int,
    val classIndex: Int,
    val score: Double,
    val x: Double,
    val y: Double,
    val w: Double,
    val h: Double,
)

/**
 * export/nms.py `postprocess_raw` 의 Kotlin 구현. 같은 fixture(nms_cases.json) 로 일치를 확인한다.
 * 역변환 · 유지는 [Letterbox.toFrame] · [retained](기하 골든 v0.1 이 고정).
 * raw 는 출력 `[1, 4+nc, A]` 를 행 우선으로 편 것: raw[c * A + i].
 */
object Postprocess {

    fun raw(
        out: FloatArray, nc: Int, anchors: Int, conf: Double, iou: Double, maxDet: Int,
        srcW: Int, srcH: Int, dstW: Int, dstH: Int, coords: String = "input_pixels",
        classAgnostic: Boolean = false,
    ): List<Detection> {
        require(out.size == (4 + nc) * anchors) { "raw size ${out.size} != ${(4 + nc) * anchors}" }
        require(coords in setOf("input_pixels", "normalized")) { "unsupported output coords: $coords" }
        val scaleX = if (coords == "normalized") dstW.toDouble() else 1.0
        val scaleY = if (coords == "normalized") dstH.toDouble() else 1.0
        val cls = IntArray(anchors)
        val best = DoubleArray(anchors)
        for (i in 0 until anchors) {
            var bc = 0
            var bs = out[4 * anchors + i].toDouble()
            for (c in 1 until nc) {
                val s = out[(4 + c) * anchors + i].toDouble()
                if (s > bs) { bs = s; bc = c }  // 동점이면 낮은 클래스 번호(numpy argmax 와 같음)
            }
            cls[i] = bc
            best[i] = bs
        }
        val cand = (0 until anchors).filter { best[it] >= conf }
            .sortedWith(compareBy<Int>({ -best[it] }, { it }))
        val boxes = Array(anchors) { i ->
            val cx = out[i].toDouble() * scaleX
            val cy = out[anchors + i].toDouble() * scaleY
            val w = out[2 * anchors + i].toDouble() * scaleX
            val h = out[3 * anchors + i].toDouble() * scaleY
            doubleArrayOf(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        }
        val kept = ArrayList<Int>()
        for (i in cand) {
            if (kept.any { j -> (classAgnostic || cls[j] == cls[i]) && iouOf(boxes[i], boxes[j]) > iou }) continue
            kept.add(i)
            if (kept.size == maxDet) break
        }
        if (kept.isEmpty()) return emptyList()
        val lb = Letterbox.of(srcW, srcH, dstW, dstH)
        return kept.mapNotNull { i ->
            val o = lb.toFrame(boxes[i], srcW, srcH)
            if (retained(o)) {
                Detection(i, cls[i], best[i], o[0], o[1], o[2] - o[0], o[3] - o[1])
            } else null
        }
    }

    /** 프레임 경계에서 자른 뒤 폭과 높이가 모두 양수인 상자를 남긴다. */
    fun retained(xyxy: DoubleArray): Boolean = xyxy[2] > xyxy[0] && xyxy[3] > xyxy[1]

    internal fun iouOf(a: DoubleArray, b: DoubleArray): Double {
        val iw = minOf(a[2], b[2]) - maxOf(a[0], b[0])
        val ih = minOf(a[3], b[3]) - maxOf(a[1], b[1])
        val inter = maxOf(iw, 0.0) * maxOf(ih, 0.0)
        val union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return if (union > 0) inter / union else 0.0
    }
}

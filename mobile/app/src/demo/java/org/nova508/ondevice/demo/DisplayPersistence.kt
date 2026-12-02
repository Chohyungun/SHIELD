package org.nova508.ondevice.demo

import org.json.JSONObject
import org.nova508.ondevice.inference.Detection

/** Matches only current boxes. One older box can vote for at most one current box per frame. */
internal class DisplayPersistence {
    private val history = ArrayDeque<List<Detection>>()
    private var lastWidth = 0
    private var lastHeight = 0

    fun reset() = history.clear()

    fun advance(boxes: List<Detection>, width: Int, height: Int): List<Detection> {
        if (width != lastWidth || height != lastHeight) reset()
        lastWidth = width
        lastHeight = height
        val keep = BooleanArray(boxes.size)
        for (previous in history) {
            val used = BooleanArray(previous.size)
            for ((i, box) in boxes.withIndex()) {
                var best = -1
                var score = 0.0
                for ((j, old) in previous.withIndex()) {
                    if (used[j] || box.classIndex != old.classIndex) continue
                    val w = minOf(box.x + box.w, old.x + old.w) - maxOf(box.x, old.x)
                    val h = minOf(box.y + box.h, old.y + old.h) - maxOf(box.y, old.y)
                    val area = maxOf(0.0, w) * maxOf(0.0, h)
                    val iou = area / (box.w * box.h + old.w * old.h - area)
                    if (iou >= 0.5 && iou > score) { best = j; score = iou }
                }
                if (best >= 0) { used[best] = true; keep[i] = true }
            }
        }
        if (history.size == 2) history.removeFirst()
        history.addLast(boxes)
        return boxes.filterIndexed { index, _ -> keep[index] }
    }

    companion object {
        fun metadata(enabled: Boolean) = JSONObject().put("n", if (enabled) 2 else 1)
            .put("m", if (enabled) 3 else 1).put("iou", 0.5).put("same_class", true)
    }
}

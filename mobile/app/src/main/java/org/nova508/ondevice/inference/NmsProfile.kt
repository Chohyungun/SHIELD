package org.nova508.ondevice.inference

import org.json.JSONObject

/** Explicitly configured preview/measurement. Events keep the published sidecar policy. */
data class NmsProfile(val mode: String, val iouPercent: Int, val floorPercent: Int) {
    val iou = iouPercent / 100.0
    val score = floorPercent / 100.0
    val classAgnostic = mode == "agnostic"

    init {
        require(mode == "aware" || mode == "agnostic")
        require(iouPercent in 40..70 && iouPercent % 10 == 0)
        require(floorPercent in 5..25 && floorPercent % 5 == 0)
    }

    fun matchesPublished(scoreCut: Double, nmsIou: Double) =
        !classAgnostic && score == scoreCut && iou == nmsIou

    fun detections(raw: FloatArray, nc: Int, anchors: Int, maxDet: Int, srcW: Int, srcH: Int,
                   dstW: Int, dstH: Int, coords: String) =
        Postprocess.raw(raw, nc, anchors, score, iou, maxDet, srcW, srcH, dstW, dstH, coords, classAgnostic)

    fun describe(maxDet: Int) = JSONObject().put("mode", mode).put("iou", iou)
        .put("score", score).put("max_det", maxDet)
}

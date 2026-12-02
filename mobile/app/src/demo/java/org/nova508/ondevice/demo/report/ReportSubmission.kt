package org.nova508.ondevice.demo.report

import org.json.JSONObject

internal const val EXPLANATION_PACK_ABSENT = "explanation_pack_absent"

internal object ReportSubmission {
    fun validSource(bundle: ReportBundle): Boolean {
        val doc = bundle.data
        if (doc.optString("data_origin") != "own_capture") return false
        return when (doc.optString("capture_source")) {
            ReportCapture.HANDHELD.source, ReportCapture.AIRBORNE.source ->
                doc.optString("schema_version") == CAMERA_BUNDLE_VERSION &&
                !doc.has("replay_source") && !doc.has("session_device_model") &&
                doc.optString("time_basis") in setOf("camera_pts_us", "elapsed_realtime_ns")
            ReportCapture.CAMERA_IMPORT.source -> doc.optString("schema_version") == REPLAY_BUNDLE_VERSION &&
                doc.optString("time_basis") == "video_pts_us" &&
                runCatching {
                    ReplaySource.parse(doc.optJSONObject("replay_source"), doc.opt("session_device_model") as? String)
                }.getOrNull()?.let {
                    !it.isPhoto || bundle.photos.size == 1
                } == true
            else -> false
        }
    }

    fun ready(bundle: ReportBundle, explanation: JSONObject?, hasPack: Boolean, includeIncomplete: Boolean): Boolean =
        validSource(bundle) && (includeIncomplete ||
            bundle.photos.isNotEmpty() && (!hasPack || explanation?.optString("status") == "ok"))

    fun encode(bundle: ReportBundle, block: JSONObject?, label: String, hasPack: Boolean): ByteArray {
        val doc = JSONObject().put("bundle", bundle.data)
        when {
            !hasPack -> doc.put("explanation", JSONObject.NULL).put("explanation_missing_reason", EXPLANATION_PACK_ABSENT)
            block != null -> doc.put("explanation", block)
            else -> doc.put("explanation_missing_reason", label)
        }
        return canonical(doc).toByteArray()
    }
}

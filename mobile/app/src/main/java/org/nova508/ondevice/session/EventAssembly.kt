package org.nova508.ondevice.session

import org.nova508.ondevice.events.InspectionEvent
import org.nova508.ondevice.inference.Detection
import org.nova508.ondevice.model.ClassMap
import java.time.Instant
import java.time.ZoneOffset

/**
 * 프레임 하나의 사건 조립(검토 M-3, 검증 규칙). `SessionRunner` 의 조립부를 동작 그대로 떼어 Android 타입
 * (Bitmap · SQLite · Context) 없이 JVM 시험이 닿게 했다. JPEG 압축 · 프레임 저장 · 큐 쓰기 · 기기 오프셋 조회는
 * 호출자(`SessionRunner`)에 남는다.
 *
 * - [decide]: 맵이 없으면(sidecar 판 1 · 미등록 맵) 사건을 만들지 않는다(검증 규칙). 맵이 있으면 검출 ·
 *   보류 프레임과, 검출 · 보류가 없는 프레임은 시간창이 찼을 때만 만든다.
 * - [build]: `captured_at` = 프레임 시각(수신 · 읽기 순간의 벽시계), `source_ref` = 128자 규칙(넘으면 `name-sha256:`),
 *   `media_ref` = 세션 ID. builder 거부는 [Outcome.Rejected] 로 돌려준다(세션은 계속한다).
 */
object EventAssembly {
    sealed class Decision {
        /** 만들지 않음과 사유. */
        data class Skip(val reason: String) : Decision()
        data class Make(val map: ClassMap) : Decision()
    }

    const val SKIP_NO_CLASS_MAP = "no_event_class_map"
    const val SKIP_NOT_DUE = "nothing_to_report"

    fun decide(classMap: ClassMap?, dets: List<Detection>, holds: List<String>, normalDue: Boolean): Decision = when {
        classMap == null -> Decision.Skip(SKIP_NO_CLASS_MAP)
        dets.isNotEmpty() || holds.isNotEmpty() || normalDue -> Decision.Make(classMap)
        else -> Decision.Skip(SKIP_NOT_DUE)
    }

    /** 세션 동안 바뀌지 않는 값. */
    data class SessionFacts(
        val dataOrigin: String, val siteId: String, val deviceId: String, val appVersion: String,
        val captureSource: String, val zoneId: String, val sessionId: String,
        val model: InspectionEvent.ModelRef, val postprocess: InspectionEvent.Postprocess,
    )

    /** 프레임 하나의 값(화소는 빼고). [offset] 은 호출자가 [wall] 에서의 기기 오프셋으로 넣는다. */
    data class FrameFacts(
        val wall: Instant, val offset: ZoneOffset, val index: Long, val sourceRef: String?,
        val width: Int, val height: Int, val jpegSha256: String, val jpegBytes: Long,
    )

    sealed class Outcome {
        data class Built(val eventId: String, val body: String) : Outcome()
        data class Rejected(val rule: String, val message: String) : Outcome()
    }

    fun build(
        eventId: String, s: SessionFacts, f: FrameFacts, dets: List<Detection>, map: ClassMap, holds: List<String>,
    ): Outcome = try {
        val body = InspectionEvent.body(
            eventId, s.dataOrigin, s.siteId, s.deviceId, s.appVersion,
            InspectionEvent.Capture(f.wall, f.offset, s.captureSource, s.zoneId,
                frameIndex = f.index, mediaRef = s.sessionId,
                sourceRef = InspectionEvent.sourceRef(f.sourceRef)),
            InspectionEvent.Image(f.jpegSha256, f.width, f.height, "image/jpeg", f.jpegBytes),
            s.model, s.postprocess, dets, map, holds,
        )
        Outcome.Built(eventId, body)
    } catch (e: IllegalArgumentException) {
        // 계약에 맞지 않는 사건은 만들지 않는다(fail-closed). 규칙 이름이 없는 거부는 "other".
        Outcome.Rejected((e as? InspectionEvent.EventRejected)?.rule ?: "other", e.message ?: "")
    }

    /** builder 거부 계수: 합계 · 첫 사유 · 규칙별 수(검토 m-8 — footer 에 규칙별로 남긴다). */
    class RejectCounter {
        var total = 0L
            private set
        var firstMessage: String? = null
            private set
        private val byRule = LinkedHashMap<String, Long>()

        fun add(r: Outcome.Rejected) {
            total++
            if (firstMessage == null) firstMessage = r.message
            byRule[r.rule] = (byRule[r.rule] ?: 0L) + 1
        }

        /** 규칙 이름 순(footer 의 결정적 순서). */
        fun byRule(): Map<String, Long> = byRule.toSortedMap()
    }
}

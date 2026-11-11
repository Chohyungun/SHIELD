package org.nova508.ondevice.input

import android.graphics.Bitmap
import org.json.JSONObject

/**
 * 프레임 하나와 단계 시각(SystemClock.elapsedRealtimeNanos — 한 기기 단조 시계).
 * tRecv0/tRecv1: 수신(파일 읽기 · 카메라 센서→콜백), tDec1: decode(코덱 출력 · YUV→RGB) 끝.
 * recvValid=false 면 수신 구간을 재지 않았다(카메라 timestamp 기준이 REALTIME 이 아닐 때).
 */
class Frame(
    val index: Long,
    val bitmap: Bitmap,
    val ptsUs: Long,
    val tRecv0: Long,
    val tRecv1: Long,
    val tDec1: Long,
    val recvValid: Boolean = true,
    val droppedBefore: Int = 0,
    val sourceRef: String? = null,
)

interface FrameSource : AutoCloseable {
    /** 서버 스키마 capture.source 값: file_replay · phone_camera_handheld · phone_camera_airborne · synthetic */
    val captureSource: String

    /** 세션 header 의 input 블록. */
    fun info(): JSONObject

    /** 다음 프레임. 파일이 끝나면(반복 아님) null, 카메라는 timeoutMs 안에 없으면 null. */
    fun next(timeoutMs: Long): Frame?

    /** 파일 재생의 원 프레임 간격(µs). 카메라는 0. */
    fun frameIntervalUs(): Long = 0
}

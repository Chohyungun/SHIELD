package org.nova508.ondevice.inference

/**
 * 입력 프레임 = EXIF 적용 프레임(model_io v0.1 §2, D19). 순수 함수만 둔다(JVM 시험 대상).
 *
 * - 화소 대응 (x_s, y_s) → (x_a, y_a) 는 model_io v0.1 §2 표, 기하 골든 `orientation_map` 과 같다.
 * - 1~8 밖(0 · 9 · 없음)은 항등이다(B 문서 §2 의 현재 동작 기술. 거부 규칙으로 바꾸려면 별도 게이트).
 * - Android 쪽은 [matrixValues] 를 `android.graphics.Matrix.setValues` 에 넣고
 *   `Bitmap.createBitmap(src, 0, 0, w, h, m, false)` 로 **한 번만** 적용한다(직각 변환이라 보간 없음).
 *   사진 해독은 BitmapFactory(EXIF 미적용)를 유지한다 — ImageDecoder 는 EXIF 를 자동 적용하므로 그 위에
 *   이 회전을 하면 두 번 돈다.
 * - 영상 컨테이너 회전(C 규칙, 검증 규칙): 시계 방향 0 · 90 · 180 · 270 → EXIF 1 · 6 · 3 · 8 과 같은
 *   방향으로 한 번 적용한다. 그 밖의 값은 세션을 거부한다(fail-closed).
 */
object Orientation {
    /** 1~8 이면 그대로, 그 밖(null 포함)은 1(항등). */
    fun normalize(o: Int?): Int = if (o != null && o in 1..8) o else 1

    fun swapsAxes(o: Int?): Boolean = normalize(o) >= 5

    /** 저장 크기 (ws, hs) → 적용 프레임 크기 (w, h). 5~8 이면 가로 · 세로가 바뀐다. */
    fun appliedSize(o: Int?, ws: Int, hs: Int): Pair<Int, Int> = if (swapsAxes(o)) Pair(hs, ws) else Pair(ws, hs)

    /** 저장 프레임 화소 index (x, y) → 적용 프레임 화소 index. */
    fun map(o: Int?, ws: Int, hs: Int, x: Int, y: Int): Pair<Int, Int> = when (normalize(o)) {
        2 -> Pair(ws - 1 - x, y)
        3 -> Pair(ws - 1 - x, hs - 1 - y)
        4 -> Pair(x, hs - 1 - y)
        5 -> Pair(y, x)
        6 -> Pair(hs - 1 - y, x)
        7 -> Pair(hs - 1 - y, ws - 1 - x)
        8 -> Pair(y, ws - 1 - x)
        else -> Pair(x, y)
    }

    /**
     * android.graphics.Matrix 값 9개(MSCALE_X, MSKEW_X, MTRANS_X, MSKEW_Y, MSCALE_Y, MTRANS_Y, 0, 0, 1).
     * 연속 좌표(화소 가장자리 기준)에서 저장 프레임 [0, ws]×[0, hs] 를 적용 프레임 [0, w]×[0, h] 로 보낸다.
     * 화소 중심 (x+½, y+½) 의 상은 [map] 의 화소 중심과 같다(JVM 시험이 고정).
     */
    fun matrixValues(o: Int?, ws: Int, hs: Int): FloatArray {
        val w = ws.toFloat()
        val h = hs.toFloat()
        return when (normalize(o)) {
            2 -> floatArrayOf(-1f, 0f, w, 0f, 1f, 0f, 0f, 0f, 1f)
            3 -> floatArrayOf(-1f, 0f, w, 0f, -1f, h, 0f, 0f, 1f)
            4 -> floatArrayOf(1f, 0f, 0f, 0f, -1f, h, 0f, 0f, 1f)
            5 -> floatArrayOf(0f, 1f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
            6 -> floatArrayOf(0f, -1f, h, 1f, 0f, 0f, 0f, 0f, 1f)
            7 -> floatArrayOf(0f, -1f, h, -1f, 0f, w, 0f, 0f, 1f)
            8 -> floatArrayOf(0f, 1f, 0f, -1f, 0f, w, 0f, 0f, 1f)
            else -> floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        }
    }

    /** 영상 회전 메타데이터(시계 방향 도) → 같은 방향의 EXIF 값. 0 · 90 · 180 · 270 밖이면 거부. */
    fun fromRotationDegrees(degrees: Int): Int = when (degrees) {
        0 -> 1
        90 -> 6
        180 -> 3
        270 -> 8
        else -> throw IllegalArgumentException("video rotation $degrees not in {0, 90, 180, 270}")
    }
}

package org.nova508.ondevice.demo.report

import android.graphics.BitmapFactory
import org.json.JSONObject
import java.util.concurrent.CancellationException
import java.io.File

internal class BundleCatalog(
    private val sessions: File,
    private val visitSession: (String, (String, String) -> Unit) -> Unit,
    private val jpegDimensions: (File) -> Pair<Int, Int>? = ::jpegSize,
) {
    data class Scan(val bundles: List<ReportBundle>, val notes: List<String>, val checkedSessions: Map<String, Long>)

    fun scan(checkpoint: () -> Unit, progress: (String) -> Unit): Scan {
        val bundles = mutableListOf<ReportBundle>()
        val notes = mutableListOf<String>()
        val checked = linkedMapOf<String, Long>()
        val folders = sessions.listFiles().orEmpty().filter { it.isDirectory && sessionPattern.matches(it.name) }
            .sortedByDescending { it.name }
        for ((index, dir) in folders.withIndex()) {
            progress("촬영 기록 확인 ${index+1} / ${folders.size}")
            try {
                require(dir.canonicalFile.parentFile == sessions.canonicalFile && dir.canonicalFile.name == dir.name)
                val header = read(dir, "header.json")
                if (reportCapture(header) == null) {
                    if (header.optJSONObject("input")?.optString("kind") == org.nova508.ondevice.demo.CameraImport.KIND) {
                        notes += "${dir.name} · 일반 카메라 영상 출처 오류"
                    }
                    continue
                }
                require(header.getString("session_id") == dir.name) { "세션 폴더 ID 불일치" }
                if (!File(dir, "footer.json").isFile) {
                    notes += "${dir.name} · 촬영 중 또는 종료 기록 없음"
                    continue
                }
                val rows = mutableMapOf<Long, RecordedFrame>()
                safeFile(dir, "frames.jsonl").useLines { lines -> lines.forEach { line ->
                    checkpoint()
                    val row = JSONObject(line)
                    val src = row.getJSONObject("src")
                    val i = row.getLong("i")
                    val frame = RecordedFrame(i, if (row.isNull("pts_us")) null else row.getLong("pts_us"),
                        row.getLong("t_ns"), src.getInt("w"), src.getInt("h"), if (src.isNull("ref")) null else src.getString("ref"))
                    require(i >= 0 && rows.put(i, frame) == null) { "프레임 번호 중복" }
                } }
                val footer = read(dir, "footer.json")
                val builder = InspectionBundles(header, footer, rows)
                visitSession(dir.name) { id, raw -> checkpoint(); builder.add(id, JSONObject(raw)) }
                val cache = mutableMapOf<EvidenceImage, Photo>()
                val found = builder.finish { evidence -> checkpoint(); cache.getOrPut(evidence) { inspect(dir.name, evidence) } }
                if (found.isEmpty()) notes += "${dir.name} · 검출 묶음 없음"
                checked[dir.name] = footer.getLong("events_queued")
                bundles += found
            } catch (e: CancellationException) { throw e }
            catch (e: Exception) {
                notes += "${dir.name} · ${if (e is IllegalArgumentException && e.message in sessionReasons) e.message else "세션·큐·사진 기록 확인 필요"}"
            }
        }
        return Scan(bundles, notes, checked)
    }

    private fun read(dir: File, name: String) = JSONObject(safeFile(dir, name).readText())

    fun confirmSource(bundle: ReportBundle) {
        val dir = File(sessions, bundle.sid)
        require(sessionPattern.matches(bundle.sid) && dir.canonicalFile == File(sessions.canonicalFile, bundle.sid))
        val header = read(dir, "header.json")
        val footer = read(dir, "footer.json")
        val model = header.getJSONObject("model")
        val capture = reportCapture(header)
        require(capture != null && capture.source == bundle.data.getString("capture_source") && bundle.sid == header.getString("session_id") &&
            bundle.sid == footer.getString("session_id") && model.getString("artifact_sha256") == bundle.data.getString("model_sha") &&
            model.getString("model_id") == bundle.data.getString("model_id") &&
            model.getString("class_map_version") == bundle.data.getString("class_map_version")) { "원본 촬영 세션 확인 필요" }
        capture.verifyEnd(footer)
        if (capture == ReportCapture.CAMERA_IMPORT) {
            val replay = replayFromHeader(header)
            require(replay.sessionDeviceModel == bundle.data.getString("session_device_model") &&
                canonical(replay.json) == canonical(bundle.data.getJSONObject("replay_source"))) {
                "일반 카메라 원본 정보가 바뀌었습니다"
            }
        }
    }

    fun photoFile(sid: String, sha: String): File {
        require(sessionPattern.matches(sid) && hashPattern.matches(sha))
        val path = File(sessions, "$sid/frames/$sha.jpg")
        require(path.canonicalFile == File(sessions.canonicalFile, "$sid/frames/$sha.jpg"))
        return path
    }

    private fun inspect(sid: String, evidence: EvidenceImage): Photo {
        val file = photoFile(sid, evidence.sha)
        if (!file.exists()) return Photo.MISSING
        if (!file.isFile || file.length() != evidence.size) return Photo.INVALID
        val size = jpegDimensions(file)
        return if (size == (evidence.width to evidence.height) && file.digest() == evidence.sha) Photo.PRESENT else Photo.INVALID
    }

    companion object {
        private fun jpegSize(file: File): Pair<Int, Int>? {
            val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(file.path, options)
            return if (options.outMimeType == "image/jpeg") options.outWidth to options.outHeight else null
        }
        private fun safeFile(dir: File, name: String) = File(dir, name).also {
            require(it.canonicalFile == File(dir.canonicalFile, name))
        }
        private val sessionReasons = setOf("기존 큐 사건 수 불일치", "처리 프레임 수 불일치", "사건 프레임 누락",
            "프레임 시각을 확인할 수 없습니다", "사건과 촬영 모델 불일치", "프레임 번호 중복", "세션 폴더 ID 불일치",
            "지원하지 않는 사건 판본", "사건 ID 본문 충돌", "지원하지 않는 분류표", "일반 카메라 영상 처리 미완료",
            "영상 PTS를 확인할 수 없습니다", "일반 카메라 원본 정보 누락", "일반 카메라 원본 정보 오류",
            "일반 카메라 원본 경로는 DCIM 아래여야 합니다", "원본 파일 종류가 다릅니다", "원본과 재생 파일의 지문 또는 크기가 맞지 않습니다",
            "일반 카메라 변환 기록이 다릅니다", "사진 EXIF 기기 모델이 누락됐습니다",
            "재분석 세션의 기기 모델이 누락됐습니다", "원본과 재분석 세션의 기기 모델이 다릅니다",
            "사진 재생은 2초 동안 초당 4프레임이어야 합니다", "원본 촬영 시각 형식이 올바르지 않습니다")
    }
}

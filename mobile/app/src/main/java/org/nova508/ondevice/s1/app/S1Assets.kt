package org.nova508.ondevice.s1.app

import org.nova508.ondevice.s1.S1CFailure
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream

/**
 * 앱 assets 읽기(검증 규칙, 미니스펙 §3-1 · §3-6). Android `AssetManager` 는 `s1.android` 의 구현이 감싸고, JVM 시험은
 * 폴더 구현을 쓴다. 상한은 읽기 **전** 가드다: 상한 + 1 바이트까지만 읽고 넘으면 멈춘다(`S1C_ASSET_TOO_LARGE`).
 * 정확한 바이트는 pin(묶음 manifest · L 표 · 맵 · schema sha)이 고정한다. 상한은 잘못 포장된 큰 파일을 막는 용도다.
 */
interface AssetSource {
    /** [dir] 바로 아래 이름(파일 · 폴더). 없으면 빈 목록. */
    fun list(dir: String): List<String>

    /** [path] 를 연다. 없거나 열 수 없으면 [IOException]. */
    fun open(path: String): InputStream
}

/** assets 한 무리: 폴더 · 파일당 상한 · 합계 상한. */
class AssetGroup(val dir: String, val perFileLimit: Int, val totalLimit: Int)

object S1Assets {
    const val ROOT = "s1"

    /** 지식 모듈 앱 묶음 6파일(검증 규칙: 파일당 32 KiB · 합계 64 KiB). */
    val KNOWLEDGE = AssetGroup("s1/knowledge/e01-phone", 32 * 1024, 64 * 1024)

    /** 언어모델 앱 stub 목록 · 상수 · 정책 · 지지표 · raw 27개(지시 B1: 파일당 128 KiB · 합계 256 KiB, S1 한정 제안값 — 측정에서 나온 수가 아니다). */
    val LLM = AssetGroup("s1/llm/e01", 128 * 1024, 256 * 1024)

    /** 언어모델 계약 schema 4개(봉투 · 레코드 v0.2 · 레코드 v0.3 · stub 목록). 상한은 C 제안값(파일당 32 KiB · 합계 64 KiB)이고 올리지 않는다. */
    val CONTRACTS = AssetGroup("s1/contracts", 32 * 1024, 64 * 1024)

    /** E 등록 맵 파일 1개. 상한은 C 제안값(4 KiB). */
    val CLASS_MAP = AssetGroup("s1/class_map", 4 * 1024, 4 * 1024)

    /** C 재생 목록(입력, B5). 상한은 C 제안값(64 KiB). */
    val REPLAY = AssetGroup("s1/replay", 64 * 1024, 64 * 1024)

    /** D 로더 profile pin 1개(로더 · reader · 시각 profile 이름과 원천 파일 해시). 상한은 C 제안값(4 KiB). */
    val PROFILES = AssetGroup("s1/profiles", 4 * 1024, 4 * 1024)

    val GROUPS = listOf(KNOWLEDGE, LLM, CONTRACTS, CLASS_MAP, REPLAY, PROFILES)

    const val STUB_SET = "stub_set.json"
    const val APP_CONSTANTS = "app_constants.json"
    const val POLICY = "policy.json"
    const val SUPPORT = "support_e01.json"
    const val CALL_SCHEMA = "phone_call.v0.2.schema.json"
    const val RECORD_SCHEMA = "analysis_local_record.v0.2.schema.json"
    const val RECORD_SCHEMA_V03 = "analysis_local_record.v0.3.schema.json"
    const val LOADER_PROFILE_PIN = "loader_profile_pin.json"
    const val STUB_SET_SCHEMA = "stub_set.v0.1.schema.json"
    const val CLASS_MAP_FILE = "e01-scratch-nc1-v1.yaml"
    const val REPLAY_FILE = "e01_replay_v1.json"

    /** 상한 + 1 바이트까지만 읽는다. 넘으면 `S1C_ASSET_TOO_LARGE`, IO 오류는 `S1C_ASSET_IO`. */
    fun readCapped(input: InputStream, limit: Int, name: String): ByteArray = input.use { s ->
        val out = ByteArrayOutputStream(minOf(limit, 64 * 1024) + 1)
        val buf = ByteArray(8192)
        try {
            while (true) {
                val want = minOf(buf.size, limit + 1 - out.size())
                if (want <= 0) throw S1CFailure(S1CApp.ASSET_TOO_LARGE, "$name over $limit bytes")
                val n = s.read(buf, 0, want)
                if (n < 0) break
                out.write(buf, 0, n)
            }
        } catch (e: IOException) {
            throw S1CFailure(S1CApp.ASSET_IO, "$name: ${e.javaClass.simpleName}")
        }
        out.toByteArray()
    }

    /** [group] 폴더의 파일 전부(하위 폴더 포함, 경로는 폴더 기준 상대)를 상한 안에서 읽는다. 이름 순서는 code unit 순. */
    fun readGroup(source: AssetSource, group: AssetGroup): Map<String, ByteArray> {
        val out = LinkedHashMap<String, ByteArray>()
        var total = 0L
        fun walk(rel: String) {
            val dir = if (rel.isEmpty()) group.dir else "${group.dir}/$rel"
            val names = try {
                source.list(dir)
            } catch (e: IOException) {
                throw S1CFailure(S1CApp.ASSET_IO, "$dir: ${e.javaClass.simpleName}")
            }
            for (n in names.sorted()) {
                val r = if (rel.isEmpty()) n else "$rel/$n"
                val sub = try {
                    source.list("${group.dir}/$r")
                } catch (e: IOException) {
                    emptyList()
                }
                if (sub.isNotEmpty()) {
                    walk(r)
                    continue
                }
                val bytes = try {
                    readCapped(source.open("${group.dir}/$r"), group.perFileLimit, r)
                } catch (e: IOException) {
                    throw S1CFailure(S1CApp.ASSET_IO, "$r: ${e.javaClass.simpleName}")
                }
                total += bytes.size
                if (total > group.totalLimit) throw S1CFailure(S1CApp.ASSET_TOO_LARGE, "${group.dir} over ${group.totalLimit} bytes")
                out[r] = bytes
            }
        }
        walk("")
        return out
    }
}

/**
 * 앱 층 C 진단(검증 규칙 B 부). 판정 코드(D `K_*` · 언어모델 계약 코드)로 꾸미지 않는다. [org.nova508.ondevice.s1.S1C] 와 따로 둔 것은
 * 그 파일이 `validator_artifact_sha256` 소스 집합에 들어 있어서다(앱 층 코드는 검증기 정의가 아니다).
 */
object S1CApp {
    const val ASSET_TOO_LARGE = "S1C_ASSET_TOO_LARGE"
    const val ASSET_IO = "S1C_ASSET_IO"
}

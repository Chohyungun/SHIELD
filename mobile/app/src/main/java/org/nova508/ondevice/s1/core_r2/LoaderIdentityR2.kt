package org.nova508.ondevice.s1.core_r2

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.LJson
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.explain.fail
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JsonReadFailure
import org.nova508.ondevice.s1.json.StrictJsonReader
import org.nova508.ondevice.s1.knowledge.BundlePins
import org.nova508.ondevice.s1.knowledge.BundleSource
import org.nova508.ondevice.s1.knowledge.KnowledgeError
import org.nova508.ondevice.s1.knowledge.KnowledgeProfile
import org.nova508.ondevice.s1.knowledge.KnowledgeV1

/**
 * 코어 r2 `knowledge_adapter_r2.LoaderIdentity` 대응: 앱이 신뢰한 로더 profile pin 바이트 · 그 해시 · 배포 커밋.
 *
 * 검증 순서는 정본과 같다 — pin 바이트 해시(`BUNDLE_HASH_MISMATCH`) → profile 이름 셋과 두 커밋 형식(`UNSUPPORTED_VERSION`) →
 * 원천 파일 목록(`BUNDLE_HASH_MISMATCH`). 정본은 원천 Python 파일을 읽어 대조하고 그 모듈을 불러온다. 이 구현에는 그 파일이 없다.
 * 그 자리에 두 결속을 둔다: profile 이름은 Kotlin 로더가 선언한 상수([KnowledgeProfile])와 같아야 하고, 원천 목록은 이 이식이
 * 기준으로 삼은 표([PORTED_SOURCES])와 경로 · 크기 · 해시가 모두 같아야 한다. pin 만 바꾸고 이식을 고치지 않은 상태를 막는 확인이며,
 * 실행 중인 바이트(APK · dex)의 증명은 아니다. 실패한 뒤 앞 판 로더로 돌아가는 경로는 없다.
 */
class LoaderIdentityR2(pinRaw: ByteArray, val expectedPinSha256: String, val releaseCommit: String) {
    private val raw = pinRaw.copyOf()

    val pinSha256: String get() = Hex.sha256(raw)

    /** `<loader_profile>;oracle=<oracle_commit>;release=<배포 커밋>;profile_sha256=<pin 바이트 해시>;type=Selection`. */
    val scopeAuthority: String
        get() {
            val pin = verified()
            return "${LJson.str(pin["loader_profile"])};oracle=${LJson.str(pin["oracle_commit"])};" +
                "release=$releaseCommit;profile_sha256=${Hex.sha256(raw)};type=Selection"
        }

    fun verifySources() {
        verified()
    }

    /** 검증 뒤에만 로더 v2 로 읽는다. 지식 모듈 판정 코드(`K_*`)는 그대로 stage `knowledge` 로 넘긴다. */
    fun load(source: BundleSource, pins: BundlePins): KnowledgeV1 {
        verified()
        return try {
            KnowledgeV1.loadV2(source, pins)
        } catch (e: KnowledgeError) {
            throw StrictFailure(e.code, e.message ?: e.code, STAGE)
        }
    }

    private fun verified(): JObj {
        if (Hex.sha256(raw) != expectedPinSha256) fail(LCode.BUNDLE_HASH_MISMATCH, "loader profile pin mismatch", STAGE)
        // 해시가 맞는 바이트는 앱이 신뢰한 pin 이다. 그래도 읽히지 않으면 해석할 수 없는 profile 로 닫는다(정본 결과 미고정).
        val pin = try {
            StrictJsonReader.read(raw, StrictJsonReader.Profile.L_READER_V1) as? JObj
        } catch (e: JsonReadFailure) {
            null
        } ?: fail(LCode.UNSUPPORTED_VERSION, "unsupported loader profile", STAGE)
        if (LJson.str(pin["loader_profile"]) != KnowledgeProfile.LOADER ||
            LJson.str(pin["reader_profile"]) != KnowledgeProfile.READER ||
            LJson.str(pin["time_profile"]) != KnowledgeProfile.TIME ||
            !COMMIT.matches(LJson.str(pin["oracle_commit"]) ?: "") ||
            !COMMIT.matches(releaseCommit)
        ) {
            fail(LCode.UNSUPPORTED_VERSION, "unsupported loader profile", STAGE)
        }
        val listed = pin["source_files"] as? JObj ?: fail(LCode.BUNDLE_HASH_MISMATCH, "loader source pin mismatch", STAGE)
        if (listed.keys != PORTED_SOURCES.keys) fail(LCode.BUNDLE_HASH_MISMATCH, "loader source pin mismatch", STAGE)
        for ((path, ref) in listed.members) {
            val (sha, size) = PORTED_SOURCES.getValue(path)
            val size0 = (ref as? JObj)?.get("size_bytes") as? JNum
            if (ref !is JObj || LJson.str(ref["sha256"]) != sha || size0 == null || !size0.isInt || size0.bigInteger() != size.toBigInteger()) {
                fail(LCode.BUNDLE_HASH_MISMATCH, "loader source pin mismatch", STAGE)
            }
        }
        return pin
    }

    companion object {
        const val STAGE = "knowledge"
        private val COMMIT = Regex("[0-9a-f]{40}")

        /** 이 로더 v2 이식이 기준으로 삼은 지식 모듈 원천 9파일(경로 → sha256 · 크기). 지식 모듈 구현 커밋 8a5b38e, 배포 a417f47 의 pin 과 같은 값이다. */
        val PORTED_SOURCES: Map<String, Pair<String, Long>> = mapOf(
            "server/report/knowledge.py" to ("61accdb7227ba53224df4648882e2aefb195b0aeb5f944b795e92356b15b14f2" to 3401L),
            "server/report/knowledge_v1.py" to ("70f1ffc4ef9dbeea6934803f18ba50bec8f322d412ed853d91757bbf420c5414" to 7166L),
            "server/report/knowledge_v1_adapter.py" to ("cb3bf7dca49b1960db5bd030c22eb12b543c23fff8352e024301ff6cb80daa29" to 3759L),
            "server/report/knowledge_v1_excerpt.py" to ("ec8ba7f3186c1e83bf4014cba7e1a08e4978bbd52e67f6e9aeca8ec448207613" to 2052L),
            "server/report/knowledge_v1_r2.py" to ("864d0175497f24ab9865f070d08afb3ac5a694561853e1d161df040c61d60bc7" to 6640L),
            "server/report/knowledge_v1_r2_validation.py" to ("dfc01c2ec0e1aa18adaa5433399a1acde30c1250c6dedd118e6a4ceb1c4eb66b" to 15295L),
            "server/report/knowledge_v1_schema.py" to ("14398e1d9ad1640783f3ab6bdf87852363cd09324b5c2475e08d71e2cc5a99d6" to 6277L),
            "server/report/knowledge_v1_validation.py" to ("bee0d8d1d23d8e2f1925e2850a47696130c548de88f8062267b2d980d611479c" to 11665L),
            "server/tools/knowledge_v1_export.py" to ("d69626463db6f4d6b0626f340df1e13dd946f56b911aea8e7bea235bb90a68d1" to 7246L),
        )
    }
}

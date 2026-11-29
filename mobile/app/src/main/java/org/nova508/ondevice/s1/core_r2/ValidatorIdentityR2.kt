package org.nova508.ondevice.s1.core_r2

/**
 * 코어 r2 의 `validator_artifact_sha256`. r2 가 쓴 VALIDATION 의 `validator_sha256` 에 들어간다.
 *
 * 값은 **Kotlin 소스 묶음**을 가리킨다 — 정본 Python 검증기 파일의 해시를 옮긴 것이 아니고, APK · dex · 실행 중인 바이트를 가리키지도 않는다.
 * 묶음: [SCOPE] 의 디렉터리 아래 `.kt` 전부(이 파일은 뺀다)와 [EXTRA] 파일. 경로는 `mobile/app/src/main/java/` 기준.
 * [EXTRA] 에는 r2 본문이 직접 가져다 쓰는 공용 자료형 · 순수 함수 · 상수의 파일이 들어 있다 — r2 본문이 `org.nova508.ondevice.s1`
 * 에서 가져오는 이름은 지식 로더(`knowledge`, 출처는 로더 profile pin 이 따로 묶는다)를 빼고 모두 이 묶음 안에 있어야 한다.
 * 값: 경로(code point) 순으로 `"<경로>\u0000<파일 sha256 hex>\n"` 줄을 이어 붙인 UTF-8 바이트의 sha256.
 * JVM 시험과 `mobile/tools/s1_validator_identity.py` 가 소스에서 따로 다시 계산해 이 상수와 다르면 실패한다.
 */
object ValidatorIdentityR2 {
    val SCOPE = listOf("org/nova508/ondevice/s1/json/", "org/nova508/ondevice/s1/core_r2/")
    val EXTRA = listOf(
        "org/nova508/ondevice/s1/S1C.kt",
        "org/nova508/ondevice/s1/S1Versions.kt",
        "org/nova508/ondevice/s1/explain/Analyze.kt",
        "org/nova508/ondevice/s1/explain/Generator.kt",
        "org/nova508/ondevice/s1/explain/LJson.kt",
        "org/nova508/ondevice/s1/explain/RequestCheck.kt",
        "org/nova508/ondevice/s1/explain/StatementCheck.kt",
        "org/nova508/ondevice/s1/explain/StrictFailure.kt",
        "org/nova508/ondevice/s1/explain/Uuid5.kt",
    )
    const val SELF = "org/nova508/ondevice/s1/core_r2/ValidatorIdentityR2.kt"

    /** 로컬 레코드 v0.3 의 `validator_contract_ref`. */
    const val CONTRACT_REF = "nova508.llm.statement-core.r2"
    const val SHA256 = "08c0e0312399fc2573404311ba1d1506fe975f1f7e6a5dd9ad9de20de7cd7c51"
}

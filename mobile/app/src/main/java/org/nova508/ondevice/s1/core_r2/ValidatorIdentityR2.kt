package org.nova508.ondevice.s1.core_r2

/**
 * 코어 r2가 만든 VALIDATION의 `validator_sha256`은 아래 범위의 Kotlin 소스 파일 바이트로 계산한다.
 * Python 정본, APK와 dex는 이 계산의 입력 범위 밖이다.
 *
 * 묶음: [SCOPE] 의 디렉터리 아래 `.kt` 전부(이 파일은 뺀다)와 [EXTRA] 파일. 경로는 `mobile/app/src/main/java/` 기준.
 * [EXTRA] 에는 r2 본문이 직접 가져다 쓰는 공용 자료형 · 순수 함수 · 상수의 파일이 들어 있다 — r2 본문이 `org.nova508.ondevice.s1`
 * 에서 가져오는 이름은 지식 로더(`knowledge`, 출처는 로더 profile pin 이 따로 묶는다)를 빼고 모두 이 묶음 안에 있어야 한다.
 * 값: 경로(code point) 순으로 `"<경로>\u0000<파일 sha256 hex>\n"` 줄을 이어 붙인 UTF-8 바이트의 sha256.
 * JVM 검증에서는 소스에서 지문을 다시 계산해 이 상수와 대조한다.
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
    const val SHA256 = "32542f49acf176854cb95654704ace429b56438602b85fed8a2d197563d11610"
}

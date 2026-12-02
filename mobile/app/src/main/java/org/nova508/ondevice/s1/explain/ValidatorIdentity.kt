package org.nova508.ondevice.s1.explain

/**
 * VALIDATION v2의 `validator_sha256`에 쓰는 Kotlin 검증기 소스 지문.
 *
 * 묶음: [SCOPE] 의 디렉터리 아래 `.kt` 전부(이 파일은 뺀다)와 [EXTRA] 파일. 경로는 `mobile/app/src/main/java/` 기준.
 * 값: 경로(code point) 순으로 `"<경로>\u0000<파일 sha256 hex>\n"` 줄을 이어 붙인 UTF-8 바이트의 sha256.
 * JVM 시험이 소스에서 다시 계산해 이 상수와 다르면 실패하므로 낡은 상수로 빌드되지 않는다(Gradle 변경 없음).
 */
object ValidatorIdentity {
    val SCOPE = listOf("org/nova508/ondevice/s1/json/", "org/nova508/ondevice/s1/explain/")
    val EXTRA = listOf("org/nova508/ondevice/s1/S1C.kt", "org/nova508/ondevice/s1/S1Versions.kt")
    const val SELF = "org/nova508/ondevice/s1/explain/ValidatorIdentity.kt"
    const val SHA256 = "a09b72d531002a1726888e7c1ac8e6efd5297a3d6ee2883aea658eabb4635916"
}

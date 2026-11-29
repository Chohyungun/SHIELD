package org.nova508.ondevice.s1.explain

/**
 * `validator_artifact_sha256`(미니스펙 §8-5, 검증 규칙). VALIDATION v2 의 `validator_sha256` 에 쓴다.
 *
 * 이 값은 **소스 묶음**을 가리킨다 — APK · dex · 실행 중인 바이트를 가리키지 않는다.
 * 묶음: [SCOPE] 의 디렉터리 아래 `.kt` 전부(이 파일은 뺀다)와 [EXTRA] 파일. 경로는 `mobile/app/src/main/java/` 기준.
 * 값: 경로(code point) 순으로 `"<경로>\u0000<파일 sha256 hex>\n"` 줄을 이어 붙인 UTF-8 바이트의 sha256.
 * JVM 시험이 소스에서 다시 계산해 이 상수와 다르면 실패하므로 낡은 상수로 빌드되지 않는다(Gradle 변경 없음).
 */
object ValidatorIdentity {
    val SCOPE = listOf("org/nova508/ondevice/s1/json/", "org/nova508/ondevice/s1/explain/")
    val EXTRA = listOf("org/nova508/ondevice/s1/S1C.kt", "org/nova508/ondevice/s1/S1Versions.kt")
    const val SELF = "org/nova508/ondevice/s1/explain/ValidatorIdentity.kt"
    const val SHA256 = "ce382ca092756a9d72553340292c5eea65d668ea388e5fa46b5015831beb20a4"
}

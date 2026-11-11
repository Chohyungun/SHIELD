plugins {
    id("com.android.application") version "9.4.1" apply false
    // AGP 9 내장 Kotlin 의 컴파일러 판을 올린다(LiteRT 2.3.0 이 Kotlin 2.4 메타데이터로 컴파일됨).
    // apply false — 플러그인을 적용하지 않고 classpath 판만 정한다.
    id("org.jetbrains.kotlin.android") version "2.4.21" apply false
}

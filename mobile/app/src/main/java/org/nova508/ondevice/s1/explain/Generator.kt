package org.nova508.ondevice.s1.explain

/**
 * 생성기 교체 경계(미니스펙 §7-1, S2). S1 구현은 봉인 raw 만 내는 [org.nova508.ondevice.s1.stub.SealedStubGenerator] 와 주입형
 * 합성 카운터뿐이고 실모델 · JNI · 모델 파일은 없다.
 * S2 는 같은 인터페이스에 실모델 구현을 넣고 봉투 판본을 올린다.
 */
interface ExplanationGenerator {
    fun generate(prompt: String, cancel: CancelToken): GeneratorOutcome
}

/**
 * L `analyze` 가 생성기 호출에서 받는 것: `(raw, finish)` 또는 TimeoutError · MemoryError · InterruptedError · 그 밖 예외.
 * [Failure] 는 그 밖 예외에 해당하며 코드는 언제나 `ADAPTER_FAILURE` 다(생성기가 오류 코드를 고르지 않는다).
 */
sealed class GeneratorOutcome {
    class Output(raw: ByteArray, val finish: String) : GeneratorOutcome() {
        private val bytes = raw.copyOf()
        val raw: ByteArray get() = bytes.copyOf()
    }
    object Timeout : GeneratorOutcome()
    object Oom : GeneratorOutcome()
    object Interrupted : GeneratorOutcome()
    class Failure(val reason: String) : GeneratorOutcome()
}

/** 합성 카운터(S1). 토큰 · 자원 측정이 아니다. */
fun interface TokenCounter {
    fun count(text: String): Int
}

/** 취소 확인. L 과 같은 두 지점(호출 전 · 출력 뒤)에서만 본다. */
fun interface CancelToken {
    fun poll(): Boolean

    companion object {
        val NEVER = CancelToken { false }
    }
}

/** L `AttemptJournal`(:59): 요청 ID 마다 새 묶음, 같은 이름 두 번 쓰기 금지. 저장 방식은 구현이 정한다(§9). */
interface ArtifactSink {
    fun begin(requestId: String): ArtifactFolder
}

fun interface ArtifactFolder {
    fun write(name: String, raw: ByteArray)
}

/**
 * L `RetrievalCapture`(s1_phone_stub.py): analyze 안에서 실제로 나온 조회 결과를 붙잡아 근거 stub 사례의 생성 단계 재확인에
 * 넘긴다. 조회가 실패하면 null 로 남는다. 조회 결과를 바꾸지 않는다.
 */
class RetrievalCapture {
    var result: org.nova508.ondevice.s1.json.JObj? = null
        internal set
}

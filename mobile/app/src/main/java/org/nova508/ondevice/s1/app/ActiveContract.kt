package org.nova508.ondevice.s1.app

import org.nova508.ondevice.s1.Hex
import org.nova508.ondevice.s1.contract.ActiveRecord
import org.nova508.ondevice.s1.contract.RecordEdition
import org.nova508.ondevice.s1.contract.S1Pins
import org.nova508.ondevice.s1.contract.TrustedPins
import org.nova508.ondevice.s1.core_r2.AnalyzeR2
import org.nova508.ondevice.s1.core_r2.KnowledgeAdapterR2
import org.nova508.ondevice.s1.core_r2.ValidatorIdentityR2
import org.nova508.ondevice.s1.explain.Analyze
import org.nova508.ondevice.s1.explain.AnalyzeResult
import org.nova508.ondevice.s1.explain.ArtifactSink
import org.nova508.ondevice.s1.explain.BundleFacts
import org.nova508.ondevice.s1.explain.CancelToken
import org.nova508.ondevice.s1.explain.ClassMapArg
import org.nova508.ondevice.s1.explain.ExplanationGenerator
import org.nova508.ondevice.s1.explain.KnowledgeAdapterPort
import org.nova508.ondevice.s1.explain.RetrievalCapture
import org.nova508.ondevice.s1.explain.SupportBinding
import org.nova508.ondevice.s1.explain.TokenCounter
import org.nova508.ondevice.s1.explain.ValidatorIdentity
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.pipeline.TemplateFallback
import org.nova508.ondevice.s1.pipeline.TemplateFallbackR2

/** 세션이 고르는 조합의 이름. */
enum class ContractChoice { LEGACY, R2 }

/**
 * 한 세션의 로더 · 코어 · 기록판 조합. 세션 시작 검사가 하나를 만들고, 그 세션 동안 바뀌지 않는다.
 *  - [Legacy]: 앞 판 로더 + 채택 코어(b23d8dc) + 레코드 v0.2.
 *  - [R2]: 로더 v2(고정 profile pin) + 코어 r2 + 레코드 v0.3.
 * 조합의 일부만 다른 쪽 것으로 바꾼 상태는 이 자료형으로 만들 수 없다. 한쪽 조합의 실패를 다른 쪽으로 다시 시도하지 않는다 —
 * 조합 선택은 세션 시작 때 한 번이고 실패 처리 분기가 아니다.
 */
sealed class ActiveContract {
    abstract val choice: ContractChoice
    abstract val edition: RecordEdition

    /** 새 레코드 · VALIDATION 에 적는 검증기 소스 묶음 식별값. */
    abstract val validatorSha256: String

    /** `retrieval_pin.config_sha256` 의 신뢰값. */
    abstract val retrievalConfigSha256: String
    abstract val manifestSha256: String
    abstract val facts: BundleFacts
    abstract fun classMap(): ClassMapArg

    /** 이 조합의 port 가 실제로 내는 조회 설정 해시(빈 조회 한 번). */
    abstract fun probeRetrievalConfigSha256(requestId: String): String

    abstract fun supportLedgerSha256(support: Set<SupportBinding>): String

    abstract fun analyze(
        requestId: String, requestRaw: ByteArray, snapshotRaw: ByteArray, policy: ByteArray, policySha256: String, sink: ArtifactSink,
        generator: ExplanationGenerator, tokenCounter: TokenCounter, support: Set<SupportBinding>, cancel: CancelToken, parentRequestId: String?,
        capture: RetrievalCapture?,
    ): AnalyzeResult

    abstract fun template(
        attempt: JObj, requestRaw: ByteArray, snapshotRaw: ByteArray, classMap: ClassMapArg, retrievalRaw: ByteArray?, policy: ByteArray,
        policySha256: String, support: Set<SupportBinding>,
    ): TemplateFallback.Result

    val activeRecord: ActiveRecord get() = ActiveRecord(edition, validatorSha256)

    /** 조합 이름만으로 아는 신뢰 상수 셋(세션이 열리지 못했을 때의 보고에도 쓴다). */
    class Trusted(val edition: RecordEdition, val validatorSha256: String, val retrievalConfigSha256: String)

    protected fun sameAs(t: Trusted) = t.edition == edition && t.validatorSha256 == validatorSha256 && t.retrievalConfigSha256 == retrievalConfigSha256

    fun pins(caseId: String): TrustedPins = S1Pins.trusted(caseId, retrievalConfigSha256)

    class Legacy(val port: KnowledgeAdapterPort) : ActiveContract() {
        override val choice = ContractChoice.LEGACY
        override val edition = RecordEdition.V02
        override val validatorSha256 = ValidatorIdentity.SHA256
        override val retrievalConfigSha256 = S1Pins.RETRIEVAL_CONFIG_SHA256
        init { check(sameAs(trusted(choice))) }
        override val manifestSha256: String get() = port.manifestSha256
        override val facts: BundleFacts get() = port.facts
        override fun classMap() = port.classMap()
        override fun probeRetrievalConfigSha256(requestId: String) =
            (port.retrieve(requestId, emptySet(), JObj(emptyList()))["retrieval_config_sha256"] as JStr).value

        override fun supportLedgerSha256(support: Set<SupportBinding>) = Hex.sha256(KnowledgeAdapterPort.encoded(Analyze.supportLedger(support)))

        override fun analyze(
            requestId: String, requestRaw: ByteArray, snapshotRaw: ByteArray, policy: ByteArray, policySha256: String, sink: ArtifactSink,
            generator: ExplanationGenerator, tokenCounter: TokenCounter, support: Set<SupportBinding>, cancel: CancelToken, parentRequestId: String?,
            capture: RetrievalCapture?,
        ) = Analyze.analyze(requestId, requestRaw, snapshotRaw, port, policy, policySha256, sink, generator, tokenCounter, support, cancel, parentRequestId, capture)

        override fun template(
            attempt: JObj, requestRaw: ByteArray, snapshotRaw: ByteArray, classMap: ClassMapArg, retrievalRaw: ByteArray?, policy: ByteArray,
            policySha256: String, support: Set<SupportBinding>,
        ) = TemplateFallback.produce(attempt, requestRaw, snapshotRaw, classMap, port.facts, retrievalRaw, policy, policySha256, support)
    }

    class R2(val port: KnowledgeAdapterR2) : ActiveContract() {
        override val choice = ContractChoice.R2
        override val edition = RecordEdition.V03
        override val validatorSha256 = ValidatorIdentityR2.SHA256
        override val retrievalConfigSha256 = S1Pins.RETRIEVAL_CONFIG_SHA256_R2
        init { check(sameAs(trusted(choice))) }
        override val manifestSha256: String get() = port.manifestSha256
        override val facts: BundleFacts get() = port.facts
        override fun classMap() = port.classMap()
        override fun probeRetrievalConfigSha256(requestId: String) =
            (port.retrieve(requestId, emptySet(), JObj(emptyList()))["retrieval_config_sha256"] as JStr).value

        override fun supportLedgerSha256(support: Set<SupportBinding>) = Hex.sha256(KnowledgeAdapterR2.encoded(AnalyzeR2.supportLedger(support)))

        override fun analyze(
            requestId: String, requestRaw: ByteArray, snapshotRaw: ByteArray, policy: ByteArray, policySha256: String, sink: ArtifactSink,
            generator: ExplanationGenerator, tokenCounter: TokenCounter, support: Set<SupportBinding>, cancel: CancelToken, parentRequestId: String?,
            capture: RetrievalCapture?,
        ) = AnalyzeR2.analyze(requestId, requestRaw, snapshotRaw, port, policy, policySha256, sink, generator, tokenCounter, support, cancel, parentRequestId, capture)

        override fun template(
            attempt: JObj, requestRaw: ByteArray, snapshotRaw: ByteArray, classMap: ClassMapArg, retrievalRaw: ByteArray?, policy: ByteArray,
            policySha256: String, support: Set<SupportBinding>,
        ) = TemplateFallbackR2.produce(attempt, requestRaw, snapshotRaw, classMap, port.facts, retrievalRaw, policy, policySha256, support)
    }

    companion object {
        /** 세션 시작 검사가 고르는 기본 조합: 로더 v2 · 코어 r2 · 레코드 v0.3. 앞 판은 저장 기록 읽기와 명시 선택으로만 남는다. */
        val DEFAULT = ContractChoice.R2

        fun trusted(choice: ContractChoice) = when (choice) {
            ContractChoice.LEGACY -> Trusted(RecordEdition.V02, ValidatorIdentity.SHA256, S1Pins.RETRIEVAL_CONFIG_SHA256)
            ContractChoice.R2 -> Trusted(RecordEdition.V03, ValidatorIdentityR2.SHA256, S1Pins.RETRIEVAL_CONFIG_SHA256_R2)
        }
    }
}

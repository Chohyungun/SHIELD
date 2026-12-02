package org.nova508.ondevice.s1.pipeline

import org.nova508.ondevice.s1.core_r2.AnalyzeR2
import org.nova508.ondevice.s1.core_r2.KnowledgeAdapterR2
import org.nova508.ondevice.s1.core_r2.LJsonR2
import org.nova508.ondevice.s1.core_r2.RequestCheckR2
import org.nova508.ondevice.s1.core_r2.StatementCheckR2
import org.nova508.ondevice.s1.core_r2.ValidatorIdentityR2
import org.nova508.ondevice.s1.explain.BundleFacts
import org.nova508.ondevice.s1.explain.ClassMapArg
import org.nova508.ondevice.s1.explain.SupportBinding
import org.nova508.ondevice.s1.json.JObj

/**
 * 코어 r2로 실패한 시도의 서식을 다시 검증한다. 조건 넷과 영수증 꼴은 [TemplateFallback] 과 같고, 요청 검사 · 읽기 · 네 검사 ·
 * 검증기 식별값만 r2 본문이다. 시도와 다른 코어로 서식을 검증하지 않는다 — r2 가 실패했다고 앞 판 코어를 부르지 않는다.
 */
object TemplateFallbackR2 {
    private val CORE = TemplateFallback.Core(
        request = RequestCheckR2::request,
        parse = LJsonR2::parse,
        validate = { raw, req, retrieval, catalog, support, trace -> StatementCheckR2.validate(raw, req, retrieval, catalog, support, trace) },
        encoded = KnowledgeAdapterR2::encoded,
        supportLedger = AnalyzeR2::supportLedger,
        validatorSha256 = ValidatorIdentityR2.SHA256,
    )

    fun produce(
        attempt: JObj,
        requestRaw: ByteArray,
        snapshotRaw: ByteArray,
        classMap: ClassMapArg,
        facts: BundleFacts,
        retrievalRaw: ByteArray?,
        policy: ByteArray,
        policySha256: String,
        support: Set<SupportBinding>,
    ): TemplateFallback.Result = TemplateFallback.produceWith(CORE, attempt, requestRaw, snapshotRaw, classMap, facts, retrievalRaw, policy, policySha256, support)
}

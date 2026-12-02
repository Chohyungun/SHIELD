package org.nova508.ondevice.s1

import java.security.MessageDigest

/**
 * 앱 진단(S1C_*) — 지식 로더 `K_*` · 언어모델 코드로 꾸미지 않는다(검증 규칙 수정 3).
 * 정본(지식 모듈 adea206 · 언어모델 b23d8dc)이 대조 자료로 결과를 고정하지 않은 경계, C 자원 가드, 세션 · 저장 실패에만 쓴다.
 * 이 코드로 거부한 입력은 대조에서 "보류" 로 세고 통과 수에 넣지 않는다.
 */
class S1CFailure(val code: String, val detail: String) : RuntimeException("$code: $detail") {
    init {
        require(code.startsWith("S1C_")) { "앱 진단 코드는 S1C_ 로 시작한다: $code" }
    }
}

object S1C {
    /**
     * 읽기 한도(검증 규칙, L 읽기 profile v1 과 같은 값): 깊이 64 · 수 토큰 64자 · 지수 4자리. 값과 세는 법은
     * [org.nova508.ondevice.s1.json.StrictJsonReader.checkLimits]. 지식 로더 네임스페이스 와 채택된 언어모델 코어 raw parse 에서만 쓴다 — 언어모델 계약 v0.2
     * 입력(봉투 · 사건 · 요청 · 레코드 · stub 목록)에서는 계약 코드 `INVALID_JSON`/parse 다(검증 규칙).
     */
    const val JSON_DEPTH = "S1C_JSON_DEPTH"
    const val JSON_NUMBER_TOKEN = "S1C_JSON_NUMBER_TOKEN"

    /** 외톨이 서로게이트 escape — 공통 호환 규칙에서 이 입력의 정본 결과를 고정하지 않음(미니스펙 §2-2 11행). 언어모델 계약 v0.2 입력은 `INVALID_JSON`/canonical. */
    const val JSON_LONE_SURROGATE = "S1C_JSON_LONE_SURROGATE"

    /** 지수 자릿수 한도: 읽기기는 4자리(위와 같은 한도), [org.nova508.ondevice.s1.json.DecimalLexeme] 는 Decimal 범위(17자리). */
    const val NUMBER_EXPONENT = "S1C_NUMBER_EXPONENT"

    /** 값 정규화 직렬화(Python int)에 실수가 온 경우 — 정본 경로에 없는 입력. */
    const val UNSUPPORTED_VALUE = "S1C_UNSUPPORTED_VALUE"

    /** Python 3.11 fromisoformat 가운데 앱이 구현한 부분집합 밖의 시각 문자열(미니스펙 §3-3, 질문 D9). */
    const val TIME_FORMAT = "S1C_TIME_FORMAT"

    /** 신뢰 pin 미정(L 2단계 기대값 고정 전) — 설명 경로를 끈다. */
    const val PIN_UNSET = "S1C_PIN_UNSET"

    /** 가짜 생성기 사례 선택: 맞는 사례 0개 / 2개 이상(게이트 수정 2). */
    const val STUB_CASE_NONE = "S1C_STUB_CASE_NONE"
    const val STUB_CASE_AMBIGUOUS = "S1C_STUB_CASE_AMBIGUOUS"

    /** 사본 · 상수 무결성(사본 sha · 크기 불일치). */
    const val COPY_INTEGRITY = "S1C_COPY_INTEGRITY"

    /** 저장소 순서 · 영수증. */
    const val STORE_ID_CONFLICT = "S1C_STORE_ID_CONFLICT"
    const val STORE_PERSIST = "S1C_STORE_PERSIST"
    const val STORE_READBACK = "S1C_STORE_READBACK"
}

object Hex {
    fun sha256(bytes: ByteArray): String = hex(MessageDigest.getInstance("SHA-256").digest(bytes))

    fun hex(bytes: ByteArray): String {
        val out = StringBuilder(bytes.size * 2)
        for (b in bytes) {
            val v = b.toInt() and 0xff
            out.append(DIGITS[v ushr 4]).append(DIGITS[v and 0x0f])
        }
        return out.toString()
    }

    private const val DIGITS = "0123456789abcdef"
    val SHA256_RE = Regex("[0-9a-f]{64}")
}

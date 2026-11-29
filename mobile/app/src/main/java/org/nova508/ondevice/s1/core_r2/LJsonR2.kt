package org.nova508.ondevice.s1.core_r2

import org.nova508.ondevice.s1.explain.LCode
import org.nova508.ondevice.s1.explain.StrictFailure
import org.nova508.ondevice.s1.json.JsonFailKind
import org.nova508.ondevice.s1.json.JsonReadFailure
import org.nova508.ondevice.s1.json.JsonValue
import org.nova508.ondevice.s1.json.StrictJsonReader

/**
 * 코어 r2 `statement_validation_r2.prescan` · `parse` 이식. 순서는 UTF-8 해독 → 전체 한도(깊이 64 · 수 토큰 64자 · 지수 4자리,
 * 문자열 안은 세지 않음) → 위치 순 parse 다. 한도 위반은 다른 parse 오류보다 먼저 `INVALID_JSON`/parse 로 닫힌다.
 * 외톨이 서로게이트 escape 는 값에 그대로 남는다(거부는 그 값을 쓰는 검사가 한다).
 *
 * 앞 판 코어의 raw 읽기([org.nova508.ondevice.s1.explain.LJson.parse])는 한도 · 외톨이 서로게이트를 보류 진단으로 두었다.
 * r2 는 그 경로를 부르지 않는다. 지식 로더의 스칼라 후처리 거부도 여기에는 없다 — 잘못 연결되면 판정으로 바꾸지 않고 그대로 던진다.
 */
object LJsonR2 {
    fun parse(raw: ByteArray): JsonValue = try {
        StrictJsonReader.read(raw, StrictJsonReader.Profile.L_READER_V1)
    } catch (e: JsonReadFailure) {
        when (e.kind) {
            JsonFailKind.DUPLICATE -> throw StrictFailure(LCode.DUPLICATE_JSON_KEY, e.detail, "parse")
            JsonFailKind.NONFINITE -> throw StrictFailure(LCode.NONFINITE_NUMBER, e.detail, "parse")
            JsonFailKind.UTF8, JsonFailKind.SYNTAX, JsonFailKind.TRAILING, JsonFailKind.LIMIT ->
                throw StrictFailure(LCode.INVALID_JSON, "${e.kind}: ${e.detail}", "parse")
            JsonFailKind.SCALAR -> throw e
        }
    }
}

package org.nova508.ondevice.demo.report

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test

class ReportLanguageTest {
    private fun entry() = ReportLanguage.Entry.parse(JSONObject().put("category_id",302).put("kind","cause")
        .put("doc_id","SYN-U").put("page","5").put("section",JSONObject.NULL).put("scope","테스트  범위")
        .put("text","팀 검수용 합성 문장.").put("scope_id","test")
        .put("entry_id","4f1c8747f702d53c4689e76441c258e50a4823a32cc4342624617e77d3244f51"))
    private fun unit() = FloatArray(1024).apply { this[0] = 1f }
    @Test fun detectorSwapKeepsOriginalBundleIdentityAndRequiresMatchingExplanationPack() {
        val c = Captures(listOf(0))
        val original = c.build().single()
        val nextSha = "b".repeat(64)
        val next = Captures(listOf(0), "20261130-100001-abcd1234", detectorSha = nextSha).build().single()
        val approved = JSONObject().put("detector_sha256", nextSha).put("class_map_version", REPORT_CLASS_MAP)
        val mismatch = PhoneExplanation.Result("검출 모델 지문 불일치", null)
        assertEquals("a".repeat(64), original.data.getString("model_sha"))
        assertEquals(nextSha, next.data.getString("model_sha"))
        assertEquals(REPORT_CLASS_MAP, next.data.getString("class_map_version"))
        assertEquals(mismatch, PhoneExplanation.unavailable(original, approved))
        assertNull(PhoneExplanation.unavailable(next, approved))
        approved.put("class_map_version", "other")
        assertEquals(mismatch, PhoneExplanation.unavailable(next, approved))
        approved.put("class_map_version", REPORT_CLASS_MAP).put("detector_sha256", original.data.getString("model_sha"))
        assertNull(PhoneExplanation.unavailable(original, approved))
        assertEquals(PhoneExplanation.Result("대표 사진 없음", null),
            PhoneExplanation.unavailable(c.build { Photo.MISSING }.single(), approved))
    }
    @Test fun stableEntryAndRetrievalRespectHumanConfirmedScope() {
        val e = entry()
        val o = ReportLanguage.observe(Captures(listOf(0)).build().single())
        assertEquals("스크래치 한 화면 최대 1개.",o.line)
        assertEquals("스크래치 누적 관측 1회(같은 결함 반복 관측 포함), 최고 검출 점수 0.7500, 대표 프레임 상자 크기(큼 1)·위치(중좌 1).",o.rationale)
        assertTrue(ReportLanguage.retrieve(o, emptySet(), listOf(e), listOf(unit()),.7) { error("범위 없음") }.isEmpty())
        assertEquals(listOf(e),ReportLanguage.retrieve(o,setOf("test"),listOf(e),listOf(unit()),1.0) { unit() })
        assertThrows(IllegalArgumentException::class.java) { ReportLanguage.norm(FloatArray(1024)) }
        val prompt = ReportLanguage.prompt("system",o,listOf(e))
        assertFalse(prompt.contains("frame_sha256"))
        assertTrue(prompt.contains("\\u003c종류와 항목 목록>"))
    }
    @Test fun forcesObservedCountsAndApprovedEvidenceNoFabricatedCandidates() {
        val e = entry()
        val o = ReportLanguage.observe(Captures(listOf(0)).build().single())
        val answer = JSONObject().put("text_summary",o.line)
            .put("text_rationale",o.rationale+" 적용 조건에 맞는 검토 후보 [${e.id}]. 검수 근거 부족으로 스크래치 조치 확인을 보류합니다.")
            .put("causes",JSONArray().put(JSONObject().put("entry_id",e.id).put("text",e.text))).put("actions",JSONArray())
        assertEquals(o.line,ReportLanguage.validate(answer.toString().toByteArray(),o,listOf(e)).getString("text_summary"))
        listOf("고유 결함 2개.", "안전합니다.").forEach { unsafe ->
            val bad = JSONObject(answer.toString()).put("text_summary", unsafe)
            assertThrows(IllegalArgumentException::class.java) { ReportLanguage.validate(bad.toString().toByteArray(),o,listOf(e)) }
        }
        assertThrows(IllegalArgumentException::class.java) { ReportLanguage.validate(answer.toString().toByteArray(),o,emptyList()) }
        answer.put("causes",JSONArray()).put("text_rationale",o.rationale+" 검수 근거 부족으로 스크래치 원인, 스크래치 조치 확인을 보류합니다.")
        assertEquals(0,ReportLanguage.validate(answer.toString().toByteArray(),o,emptyList()).getJSONArray("actions").length())
    }
}

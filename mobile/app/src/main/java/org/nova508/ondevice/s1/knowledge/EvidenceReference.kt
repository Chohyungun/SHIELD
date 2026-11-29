package org.nova508.ondevice.s1.knowledge

import org.nova508.ondevice.s1.json.J
import org.nova508.ondevice.s1.json.JArr
import org.nova508.ondevice.s1.json.JBool
import org.nova508.ondevice.s1.json.JNum
import org.nova508.ondevice.s1.json.JObj
import org.nova508.ondevice.s1.json.JStr
import org.nova508.ondevice.s1.json.PyText

/**
 * D `knowledge_v1_adapter.py` 의 `evidence_reference`(:16) · `render_evidence_refs`(:80) 이식.
 * 범위 미확인 항목은 조건 이름과 감사 ID 만 내고 후보 본문을 내지 않는다(D 동작 그대로).
 */
object EvidenceReference {
    private val TITLES = mapOf(
        "definition" to "용어 설명", "observation" to "문헌의 관찰 사례", "check" to "추가 확인 사항",
        "cause" to "가능한 원인", "action" to "조치 후보",
    )
    private val AREA_LABEL = mapOf("domain" to "직접 근거", "common" to "공통 참고", "extension" to "검출 범위 밖 참고")

    fun of(entry: SelectedEntry): JObj {
        val e = entry.payload
        val a = entry.approval
        return J.obj(
            "entry_id" to e["entry_id"]!!,
            "entry_sha256" to e["entry_sha256"]!!,
            "chunk_id" to e["chunk_id"]!!,
            "area" to JStr(entry.area),
            "kind" to e["kind"]!!,
            "relation" to e["relation"]!!,
            "source" to e["source"]!!,
            "scope" to e["scope"]!!,
            "dependencies" to e["dependencies"]!!,
            "knowledge_version" to JStr(entry.knowledgeVersion),
            "manifest_sha256" to JStr(entry.manifestSha256),
            "approval" to J.obj(
                "policy_ref" to JStr(entry.approvalPolicyRef),
                "approver" to a["approver"]!!,
                "role" to a["role"]!!,
                "decided_at" to a["decided_at"]!!,
            ),
            "synthetic" to JBool(entry.synthetic),
        )
    }

    fun render(selection: Selection): String {
        val lines = ArrayList<String>()
        for (e in selection.eligible) {
            val p = e.payload
            val s = p["source"] as JObj
            val kind = (p["kind"] as JStr).value
            val summary = ((p["scope"] as JObj)["summary"] as JStr).value
            lines.add(
                "[적용 가능 · ${AREA_LABEL.getValue(e.area)} · ${TITLES.getValue(kind)}] ${(p["text"] as JStr).value} " +
                    "(출처 ${(s["source_id"] as JStr).value} PDF p.${(s["pdf_page"] as JNum).bigInteger()}; " +
                    "적용 범위: $summary; ${e.entryId})",
            )
        }
        for (e in selection.unknownScope) {
            val eid = e.entryId
            val conditions = selection.scopeIssues.getValue(eid)
                .filter { (it["reason"] as JStr).value == "missing" }
                .map { (it["condition"] as JStr).value }
                .toSortedSet(PyText.CODE_POINT_ORDER)
            val question = if (conditions.isNotEmpty()) conditions.joinToString(", ") + " 값을 확인해 주세요." else "확장 근거 활성 여부를 확인해 주세요."
            lines.add("[범위 확인 필요] $question 적용 여부는 미확인입니다. (감사 참조 $eid)")
        }
        return lines.joinToString("\n")
    }

    /** D 조회 대조 기대와 같은 모양의 결과(`s1_syn_bundle.run_oracle` query 분기). */
    fun queryResult(selection: Selection): JObj {
        fun pairs(list: List<SelectedEntry>) = JArr(list.map { J.obj("entry_id" to JStr(it.entryId), "entry_sha256" to JStr(it.entrySha256)) })
        return J.obj(
            "valid" to JBool(true),
            "error_code" to org.nova508.ondevice.s1.json.JNull,
            "buckets" to J.obj(
                "eligible" to pairs(selection.eligible),
                "unknown_scope" to pairs(selection.unknownScope),
                "outside_scope" to pairs(selection.outsideScope),
            ),
            "scope_issues" to J.obj(selection.scopeIssues.map { (k, v) -> k to JArr(v) }),
            "context" to selection.context,
            "knowledge_version" to JStr(selection.knowledgeVersion),
            "manifest_sha256" to JStr(selection.manifestSha256),
            "rendered" to JStr(render(selection)),
            "eligible_evidence" to JArr(selection.eligible.map { of(it) }),
        )
    }
}

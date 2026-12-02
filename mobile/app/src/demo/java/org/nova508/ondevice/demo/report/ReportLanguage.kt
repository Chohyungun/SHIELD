package org.nova508.ondevice.demo.report

import org.json.JSONArray
import org.json.JSONObject
import org.nova508.ondevice.s1.json.CanonicalWriter
import org.nova508.ondevice.s1.json.StrictJsonReader
import java.math.BigDecimal
import java.math.RoundingMode
import kotlin.math.sqrt

/** Port of L's report6 observation, retrieval, prompt and exact answer checks. */
internal object ReportLanguage {
    data class Entry(val id: String, val category: String, val kind: String, val scopeId: String,
                     val scope: String, val text: String, val doc: String, val page: String, val section: String?) {
        fun citation() = JSONObject().put("entry_id", id).put("doc_id", doc).put("page", page)
            .put("section", section ?: JSONObject.NULL)
        fun prompt() = JSONObject().put("entry_id", id).put("category_id", category.toInt()).put("kind", kind)
            .put("scope", scope).put("text", text)
        companion object {
            fun parse(row: JSONObject): Entry {
                val cat = row.getInt("category_id")
                val kind = row.getString("kind")
                val parts = JSONArray().put(cat).put(kind)
                for (field in listOf("doc_id", "page", "section", "scope", "text")) parts.put(row.get(field))
                val id = CanonicalWriter.bytes(StrictJsonReader.read(parts.toString().toByteArray()), CanonicalWriter.Numbers.LEXEME).sha256()
                require(id == row.getString("entry_id") && cat in 302..303 && kind in setOf("cause", "action"))
                return Entry(id, cat.toString(), kind, row.getString("scope_id"), row.getString("scope"), row.getString("text"),
                    row.getString("doc_id"), row.getString("page"), if (row.isNull("section")) null else row.getString("section"))
            }
        }
    }
    val categories = mapOf("302" to "스크래치", "303" to "도막떨어짐")
    data class Observation(val facts: JSONObject, val line: String, val rationale: String) {
        fun query() = "Instruct: 도장 검출 관찰과 범위에 맞는 원인·조치 근거를 검색한다.\nQuery: $line $rationale"
    }
    fun observe(b: ReportBundle): Observation {
        val facts = JSONObject()
        val summary = mutableListOf<String>()
        val rationale = mutableListOf<String>()
        for ((key, label) in categories) {
            val peak = b.data.getJSONObject("max_boxes_per_frame_by_class").getInt(key)
            if (peak == 0) continue
            val total = if (b.photoReplay) null else b.data.getJSONObject("cumulative_detections_by_class").getInt(key)
            // Python format(.4f) rounds the exact binary64 value to nearest/even.
            val score = BigDecimal(b.data.getJSONObject("max_score_by_class").getDouble(key)).setScale(4, RoundingMode.HALF_EVEN).toPlainString()
            val sizes = sortedMapOf<String, Int>()
            val positions = sortedMapOf<String, Int>()
            for (photo in b.photos) for (box in photo.getJSONArray("boxes").objects()) {
                if (box.getInt("class").toString() != key) continue
                val xy = box.getJSONArray("xyxy_norm")
                val (x, y, x2, y2) = List(4) { xy.getDouble(it) }
                val area = (x2-x)*(y2-y)
                val size = if (area < .01) "작음" else if (area < .05) "중간" else "큼"
                val pos = listOf("상", "중", "하")[((y+y2)*1.5).toInt().coerceAtMost(2)] +
                    listOf("좌", "중앙", "우")[((x+x2)*1.5).toInt().coerceAtMost(2)]
                sizes[size] = sizes.getOrDefault(size, 0) + 1
                positions[pos] = positions.getOrDefault(pos, 0) + 1
            }
            val observation = JSONObject().put("maximum", peak).put("score", score)
                .put("size", JSONObject(sizes as Map<*, *>)).put("position", JSONObject(positions as Map<*, *>))
            if (total != null) observation.put("cumulative", total)
            facts.put(key, observation)
            summary += "$label 한 화면 최대 ${peak}개"
            fun counts(values: Map<String, Int>) = values.entries.joinToString(", ") { "${it.key} ${it.value}" }
            val location = if (sizes.isEmpty()) "대표 프레임 상자 분포 미상" else "대표 프레임 상자 크기(${counts(sizes)})·위치(${counts(positions)})"
            val count = if (total == null) "" else "누적 관측 ${total}회(같은 결함 반복 관측 포함), "
            rationale += "$label ${count}최고 검출 점수 $score, $location"
        }
        require(summary.isNotEmpty())
        val prefix = if (b.photoReplay) "사진 1장 · " else ""
        return Observation(facts, summary.joinToString(" · ", prefix = prefix, postfix = "."),
            rationale.joinToString(" · ", postfix = "."))
    }
    fun norm(v: FloatArray): Double {
        require(v.size == 1024)
        return sqrt(v.sumOf { it.toDouble()*it }).also { require(it in .999..1.001) }
    }
    fun retrieve(obs: Observation, scopes: Set<String>, entries: List<Entry>, vectors: List<FloatArray>,
                 minimum: Double, embed: (String) -> FloatArray): List<Entry> {
        val eligible = entries.indices.filter { obs.facts.has(entries[it].category) && entries[it].scopeId in scopes }
        if (eligible.isEmpty()) return emptyList()
        val query = embed(obs.query())
        val qnorm = norm(query)
        return eligible.map { i ->
            val v = vectors[i]
            val similarity = query.indices.sumOf { query[it].toDouble()*v[it] } / (qnorm*norm(v))
            similarity to entries[i]
        }.filter { it.first >= minimum }
            .sortedWith(compareByDescending<Pair<Double, Entry>> { it.first }.thenBy { it.second.id })
            .map { it.second }.distinctBy { it.category to it.kind }
    }

    fun prompt(system: String, o: Observation, hits: List<Entry>): String {
        val payload = JSONObject().put("request", "이 묶음의 검출 근거를 설명해 주세요.").put("observation", o.facts)
            .put("text_summary", o.line).put("observation_rationale", o.rationale)
            .put("rationale_format", "관찰 근거 뒤에 검색이 있으면 ' 적용 조건에 맞는 검토 후보 [entry_id]….'를, 없는 클래스별 원인·조치가 있으면 ' 검수 근거 부족으로 <종류와 항목 목록> 확인을 보류합니다.'를 쓴다.")
            .put("retrieved", JSONArray(hits.map { it.prompt() }))
        val user = canonical(payload).replace("<", "\\u003c")
        return "<|im_start|>system\n$system<|im_end|>\n<|im_start|>user\n$user<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    }

    fun validate(raw: ByteArray, o: Observation, hits: List<Entry>): JSONObject {
        require(raw.size in 1..32768)
        val actual = CanonicalWriter.text(StrictJsonReader.read(raw), CanonicalWriter.Numbers.LEXEME)
        val missing = categories.keys.filter(o.facts::has).flatMap { cat ->
            listOf("cause", "action").filter { kind -> hits.none { it.category == cat && it.kind == kind } }
                .map { categories.getValue(cat) + if (it == "cause") " 원인" else " 조치" }
        }
        val rationale = buildString {
            append(o.rationale)
            if (hits.isNotEmpty()) append(hits.joinToString(" ", " 적용 조건에 맞는 검토 후보 ", ".") { "[${it.id}]" })
            if (missing.isNotEmpty()) append(" 검수 근거 부족으로 ${missing.joinToString(", ")} 확인을 보류합니다.")
        }
        val expected = JSONObject().put("text_summary", o.line).put("text_rationale", rationale)
        for (kind in listOf("cause", "action")) expected.put(kind + "s", JSONArray(hits.filter { it.kind == kind }.map {
            JSONObject().put("text", it.text).put("entry_id", it.id)
        }))
        require(actual == canonical(expected)) { "생성 문장·근거 대조 실패" }
        return JSONObject(actual)
    }
}

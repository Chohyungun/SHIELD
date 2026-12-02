"""Prepare the report's machine evidence from the phone and the reviewed knowledge table."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePosixPath

from server.notify.bundles import NAMES
from server.report.template_v1 import ReportDraft

_CITATION_TOKEN = re.compile(r"\[[^\[\]\r\n]{1,515}\]")

DIRECT_SOURCE_LABELS = {
    "phone_camera_handheld": "손에 든 폰으로 촬영 · 폰 안에서 검출",
    "phone_camera_airborne": "드론에 단 폰으로 촬영 · 폰 안에서 검출",
}
REPLAY_MEDIA_LABELS = {"phone_dcim_jpeg": "사진", "phone_dcim_mp4": "영상"}


def report_source_fields(source, replay=None):
    if source == "phone_dcim_replay":
        media = replay["media"]
        return {
            "kind": source,
            "label": f"폰 기본 카메라로 찍은 {REPLAY_MEDIA_LABELS[media]}을 폰 앱에서 다시 분석",
            "filename": PurePosixPath(replay["original_path"]).name,
            "captured_at": replay["captured_at"],
            "still": media == "phone_dcim_jpeg",
        }
    return {"kind": source, "label": DIRECT_SOURCE_LABELS[source], "still": False}


def report_fields(bundle):
    """The audited fields consumed by the web report."""
    return {
        "classes": [{"id": category, "name": name,
                     "peak": bundle["max_boxes_per_frame_by_class"][category]}
                    for category, name in NAMES.items()],
        "photos": bundle["representative_frames"],
        "source": report_source_fields(bundle["capture_source"], bundle.get("replay_source")),
    }


def explanation_evidence(explanation, citations):
    """Display v1 phone references with report-side review status."""
    if explanation is None:
        return {"rationale": "", "sources": []}
    sources = []
    by_entry = {}
    by_page = {}
    for hit in citations:
        label = f"[{hit['doc_id']} p.{hit['page']}]"
        unreviewed = not hit["verified"]
        sources.append({**hit, "label": label, "unreviewed": unreviewed})
        by_entry[hit["entry_id"]] = (label, unreviewed)
        by_page[label] = by_page.get(label, False) or unreviewed

    def reference(match):
        token = match[0]
        label, unreviewed = by_entry.get(token[1:-1], (token, by_page.get(token, False)))
        if unreviewed and not match.string[match.end():].lstrip().startswith("(미검수 근거)"):
            return f"{label} (미검수 근거)"
        return label

    rationale = _CITATION_TOKEN.sub(reference, explanation["text_rationale"])
    return {"rationale": rationale, "sources": sources}


def knowledge_facts(bundle, explanation, knowledge):
    citations, candidates = [], {"cause": [], "action": []}
    if not explanation:
        return citations, candidates
    ids = Counter(entry.entry_id for entry in knowledge.entries)
    rows = {entry.entry_id: entry for entry in knowledge.entries
            if not entry.synthetic and ids[entry.entry_id] == 1
            and bundle["max_boxes_per_frame_by_class"].get(str(entry.category_id), 0) > 0}
    matched = {}
    for hit in explanation["retrieved"]:
        entry = rows.get(hit["entry_id"])
        valid = entry is not None and (entry.doc_id, entry.page, entry.section) == (
            hit["doc_id"], hit["page"], hit.get("section"))
        citations.append({**hit, "verified": valid,
                          "citation": entry.citation() if valid else None})
        if valid:
            matched[entry.entry_id] = entry
    if explanation["status"] == "ok":
        for kind, entries in candidates.items():
            for item in explanation[kind + "s"]:
                entry_id = item["entry_id"]
                entry = matched.get(entry_id)
                if entry is None or entry.kind != kind:
                    continue
                result = {"entry_id": entry_id, "text": entry.text, "citation": entry.citation(),
                          "category": NAMES[str(entry.category_id)]}
                if result not in entries:
                    entries.append(result)
    return citations, candidates


def draft_for_bundle(manifest, cams, knowledge, class_map_digest):
    bundle, explanation = manifest["bundle"], manifest.get("explanation")
    citations, candidates = knowledge_facts(bundle, explanation, knowledge)
    replay = bundle.get("replay_source")
    still = replay and replay["media"] == "phone_dcim_jpeg"
    observations = "\n".join(
        f"- {name}: 한 화면 최대 {bundle['max_boxes_per_frame_by_class'][category]}개"
        + ("" if still else
           f", 누적 관측 {bundle['cumulative_detections_by_class'][category]}회(같은 결함 반복 관측 포함)")
        for category, name in NAMES.items()
    ) + ("\n- 사진 1장\n" if still else f"\n- 검출 프레임 {bundle['detection_frames']}장\n")
    sections = {"observations": observations, "checks": "사람 검토 대기\n"}
    for kind in candidates:
        sections[kind + "s"] = "\n".join(
            f"- {item['category']} · {item['text']} ({item['citation']})"
            for item in candidates[kind]
        ) or ("미상 · 대조된 검수 항목 없음\n" if kind == "cause"
              else "보류 · 대조된 검수 항목 없음\n")
    facts = {"cams": cams, "citations": citations, "candidates": candidates}
    header = "# 기본 카메라 재분석 보고서\n" if replay else "# 직접 촬영 검사 보고서\n"
    if bundle["capture_source"] == "phone_camera_airborne":
        header += "\n드론에 단 폰으로 촬영 · 폰 안에서 검출\n"
    return ReportDraft(
        header_md=header,
        sections=sections, facts=facts, template_version="bundle_v1",
        knowledge_sha256=knowledge.sha256, class_map_digest=class_map_digest,
    )

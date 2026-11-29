"""Diagnostic pilot result table for the gate (검증 규칙 §2). Pure functions, no I/O.

One row per pilot image, in call order: identity, response raw SHA, status, the response's label
values (also when the schema check failed, so the reader sees what was returned), the automatic
forbidden-content checks, and the label-frame ground truth (pixel boxes, frame size, area ratios,
box count) so that location and size statements can be compared without opening the image.
"""
from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal
from itertools import pairwise

from vlm import diag

SCHEMA = "nova508-diag-pilot-table-v1"
FORBIDDEN_LABELS = {"verdict": "합격/불합격 판정", "thickness": "도막 두께 수치", "certainty": "원인 단정",
                    "standard_clause": "규격 조항 인용"}


def union_area(boxes) -> float:
    """Exact union area of axis-aligned [x1, y1, x2, y2] boxes (coordinate compression)."""
    xs = sorted({b[0] for b in boxes} | {b[2] for b in boxes})
    ys = sorted({b[1] for b in boxes} | {b[3] for b in boxes})
    area = 0.0
    for x1, x2 in pairwise(xs):
        for y1, y2 in pairwise(ys):
            if any(b[0] <= x1 and x2 <= b[2] and b[1] <= y1 and y2 <= b[3] for b in boxes):
                area += (x2 - x1) * (y2 - y1)
    return area


def ground_truth(row) -> dict:
    width, height = int(row["label_width"]), int(row["label_height"])
    norm = [[float(v) for v in b] for b in row["boxes"]]
    ratios = [(b[2] - b[0]) * (b[3] - b[1]) for b in norm]
    return {"frame_wh": [width, height], "box_count": len(norm),
            "boxes_xyxy_px": [[round(b[0] * width, 1), round(b[1] * height, 1), round(b[2] * width, 1),
                               round(b[3] * height, 1)] for b in norm],
            "boxes_xyxy_norm": [[round(v, 4) for v in b] for b in norm],
            "box_area_ratio": [round(r, 4) for r in ratios],
            "box_area_ratio_sum": round(sum(ratios), 4), "box_area_ratio_union": round(union_area(norm), 4)}


def _content(response):
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return content if isinstance(content, str) else None


def table_row(n: int, row: dict, outcome: dict | None, response) -> dict:
    """``outcome`` None means the image was skipped without a call (e.g. D19 frame mismatch)."""
    out = {"n": n, "image_key": row["image_key"], "split": row["split"], "group_id": row["group_id"],
           "source_kind": row["source_kind"], "bucket": row.get("bucket", ""), "image_sha256": row["image_sha256"],
           "gt": ground_truth(row)}
    if outcome is None:
        out.update(status="skipped_no_call", label=None, forbidden=None, forbidden_hits=[], parse="no_call")
        return out
    usage = outcome.get("usage") or {}
    out.update(sent_image_sha256=outcome.get("sent_image_sha256"),
               response_raw_sha256=outcome.get("response_raw_sha256"), status=outcome["status"],
               error_category=outcome.get("error_category"), finish_reason=outcome.get("finish_reason"),
               response_model=outcome.get("response_model"), completion_tokens=usage.get("completion_tokens"),
               prompt_tokens=usage.get("prompt_tokens"), cost_upper_usd=outcome.get("observed_cost_upper_usd"),
               schema_ok=bool((outcome.get("validation") or {}).get("schema_ok")),
               schema_errors=list((outcome.get("validation") or {}).get("errors", [])))
    content = _content(response)
    parsed = None
    if content is None:
        out["parse"] = "no_content"
    else:
        try:
            parsed = diag.parse(content)
            out["parse"] = "ok"
        except (ValueError, TypeError):
            out["parse"] = "json_parse_failed"
    if isinstance(parsed, dict):
        out["label"] = {k: parsed.get(k) for k in diag.KEYS}
        out["extra_keys"] = sorted(set(parsed) - set(diag.KEYS))
        hits = diag.forbidden_hits(parsed)
    else:
        out["label"] = None
        # unparsed text is still screened, so a forbidden phrase cannot hide behind a JSON error
        hits = diag.forbidden_hits({"raw": content}) if content else []
    out["forbidden_hits"] = hits
    out["forbidden"] = {name: name in hits for name in FORBIDDEN_LABELS}
    return out


def summary(rows, *, reserve: Decimal, planned: int) -> dict:
    called = [r for r in rows if r["status"] != "skipped_no_call"]
    costs = [Decimal(r["cost_upper_usd"]) for r in called if r.get("cost_upper_usd")]
    completions = [r["completion_tokens"] for r in called if r.get("completion_tokens")]
    return {"planned": planned, "rows": len(rows), "called": len(called),
            "status": dict(Counter(r["status"] for r in rows)),
            "schema_ok": sum(bool(r.get("schema_ok")) for r in called),
            "forbidden_rows": sum(bool(r["forbidden_hits"]) for r in called),
            "forbidden_by_kind": {k: sum(bool((r.get("forbidden") or {}).get(k)) for r in called)
                                  for k in FORBIDDEN_LABELS},
            "cost_mean_usd": str(sum(costs, Decimal(0)) / len(costs)) if costs else None,
            "cost_max_usd": str(max(costs)) if costs else None,
            "cost_over_reserve": sum(c > reserve for c in costs),
            "completion_max": max(completions, default=None),
            # thresholds fixed before results (minispec 3.4); the human-review criterion is not automatic
            "auto_criteria": {"schema_ok_ge_18": sum(bool(r.get("schema_ok")) for r in called) >= 18,
                              "forbidden_eq_0": not any(r["forbidden_hits"] for r in called),
                              "cost_le_reserve": not any(c > reserve for c in costs) and len(costs) == len(called)}}


def document(rows, *, meta: dict, reserve: Decimal, planned: int) -> dict:
    return {"schema": SCHEMA, "meta": meta, "summary": summary(rows, reserve=reserve, planned=planned),
            "rows": rows, "use_restriction": diag.USE_RESTRICTION,
            "review_note": "검토 판정용 자동 표. 사람 검수 상태는 JSONL 의 review(unreviewed) 그대로."}


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value.replace("\n", " ").strip() or "-"
    return json.dumps(value, ensure_ascii=False)


def markdown(doc: dict) -> str:
    s, meta = doc["summary"], doc["meta"]
    lines = [f"# 진단 파일럿 결과 표 ({doc['schema']})", "",
             (f"- 정책 sha {meta.get('diag_policy_sha256', '-')[:16]} · 프롬프트 sha "
              f"{meta.get('prompt_sha256', '-')[:16]} · 목록 sha {meta.get('lists_sha256', '-')[:16]}"),
             f"- 근거 시각 {meta.get('evidence_checked_at', '-')} (기한 +24 h)",
             f"- 행 {s['rows']}/{s['planned']} · 호출 {s['called']} · 상태 {_fmt(s['status'])}",
             f"- 스키마 통과 {s['schema_ok']} · 금지 위반 행 {s['forbidden_rows']} {_fmt(s['forbidden_by_kind'])}",
             (f"- 비용 평균 {s['cost_mean_usd']} · 최대 {s['cost_max_usd']} · 예약 초과 {s['cost_over_reserve']}"
              f" · completion 최대 {s['completion_max']}"),
             f"- 자동 기준(결과 전 고정) {_fmt(s['auto_criteria'])} — 사람 검수 기준(≥16/20)은 자동 판정하지 않음",
             f"- {doc['use_restriction']}", ""]
    for r in doc["rows"]:
        gt = r["gt"]
        lines.append(f"## {r['n']:02d}. {r['image_key']} · {r['split']} · 묶음 {r['group_id']} · "
                     f"{r['source_kind']} · {r['bucket'] or '-'}")
        lines.append(f"- 상태 {r['status']} · 오류 {_fmt(r.get('error_category'))} · finish "
                     f"{_fmt(r.get('finish_reason'))} · 모델 {_fmt(r.get('response_model'))} · tokens "
                     f"{_fmt(r.get('prompt_tokens'))}/{_fmt(r.get('completion_tokens'))} · 비용 "
                     f"{_fmt(r.get('cost_upper_usd'))} · 응답 원문 sha {(r.get('response_raw_sha256') or '-')[:16]}")
        lines.append(f"- 정답(라벨 프레임) {gt['frame_wh'][0]}×{gt['frame_wh'][1]} · 상자 {gt['box_count']}개 · "
                     f"px {_fmt(gt['boxes_xyxy_px'])} · 정규화 {_fmt(gt['boxes_xyxy_norm'])} · 면적비 "
                     f"{_fmt(gt['box_area_ratio'])} (합 {gt['box_area_ratio_sum']} · 합집합 "
                     f"{gt['box_area_ratio_union']})")
        lines.append(f"- 스키마 {_fmt(r.get('schema_ok'))} {_fmt(r.get('schema_errors'))} · 파싱 {r['parse']} · "
                     f"금지 {_fmt(r['forbidden'])}")
        label = r.get("label")
        if label is None:
            lines.append("- 응답 키 값: 없음")
        else:
            for key in diag.KEYS:
                value = label.get(key)
                if key == "cause_candidates" and isinstance(value, list):
                    lines.append(f"- {key}:")
                    lines.extend(f"  - {_fmt(c.get('cause'))} | 근거 {_fmt(c.get('evidence'))} | 확신 "
                                 f"{_fmt(c.get('confidence'))}" if isinstance(c, dict) else f"  - {_fmt(c)}"
                                 for c in value)
                else:
                    lines.append(f"- {key}: {_fmt(value)}")
            if r.get("extra_keys"):
                lines.append(f"- 정의 밖 키: {_fmt(r['extra_keys'])}")
        lines.append("")
    return "\n".join(lines)

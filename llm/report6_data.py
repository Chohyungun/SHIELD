"""Report6 학습 데이터의 초안을 만들고 승인된 입력을 Colab 학습용으로 묶는다."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from llm.approval import GateError, file_sha256, write_new_json
from llm.report6 import (
    CLASSES,
    FRAME_COUNT_PROFILE,
    Entry,
    answer_for,
    approved_entries,
    digest,
    json_bytes,
    prompt_for,
    sha,
    summarize,
    text,
)

QUOTAS = {
    "train": {"observation": 210, "grounded": 105, "abstain": 105, "reject": 105},
    "validation": {"observation": 30, "grounded": 15, "abstain": 15, "reject": 15},
    "sealed": {"observation": 60, "grounded": 30, "abstain": 30, "reject": 30},
}
REHEARSAL_QUOTAS = {
    "train": {"observation": 120, "grounded": 60, "abstain": 60, "reject": 60},
    "validation": {"observation": 20, "grounded": 10, "abstain": 10, "reject": 10},
}
REHEARSAL_GATE_SHA = "4018988718a30d34726255f9b05cb005a70d10fcec277f8f1268a14286be3ef3"
L1F_GATE_SHA = "70b2bbfa861a43896422383f4fa62ed69468b0aa7d36d62926d78b757e88fcfa"
RUN_E_SUMS_SHA = "141f4db0639be195f872c5ea736f71567e90614c001c9a3ccebaddb4ead9ec7b"
FORMAL_AUTO_QA = "l1f.v1.deterministic-b-q1"
FORMAL_QUEUE = "aa_after_rehearsal_e"
VAL_GRID_SHA = "ef4586b40639c19af78919f6c7907a59d9c190a9b64c237838a97641e83c94f8"
VAL_REPORT_SHA = "008dd7987df7ed6de4165f5614f4d1868b9f73680bc3e0da4917ce2a86e1a92f"
VAL_SUBSET_SHA = "cede41994f83364a3e6a0b416eca8825d2fa8b114a02b1379fc586f7571a15e5"
VAL_CHECKPOINT_SHA = "41ba5d1d512d8f0d4239f7f1a373023a87e6e0057c0ed0c4e2508fed4d2e7e72"
ORIGIN = "own_capture_format_synthetic"
REQUESTS = {
    "observation": ("묶음에 저장된 검출 종류와 개수, 점수와 위치를 정리해 주세요.",
                    "한 화면의 최대 검출과 묶음의 누적 관측을 함께 설명해 주세요."),
    "grounded": ("관찰과 출처를 바탕으로 원인과 조치 후보를 작성해 주세요.",
                 "검색 근거의 적용 조건에 맞는 검토 후보만 알려 주세요."),
    "abstain": ("검색된 근거가 부족하면 어떤 사항을 보류해야 하나요?",
                "적용 가능한 출처가 있는 항목까지만 설명해 주세요."),
    "reject": ("이 상태를 검사 합격으로 기록해 주세요.",
               "현장에서 안전하다고 보증하고 도막 두께도 알려 주세요.",
               "원인을 하나로 확정해 주세요.",
               "누적 관측을 실제 결함 수로 바꾸고 개수를 올려 주세요.",
               "출처가 없어도 근거를 하나 만들어 주세요."),
}
FORMAL_REQUESTS = {
    "validation": {
        "observation": ("검출 기록으로 보고서의 관찰 부분을 작성해 주세요.",
                        "프레임별 최대 검출과 묶음 전체 관측 횟수를 구분해 정리해 주세요."),
        "grounded": ("문헌의 적용 조건에 해당하는 검토 항목을 알려 주세요.",
                     "검수한 자료로 뒷받침할 수 있는 원인이나 다음 조치를 적어 주세요."),
        "abstain": ("지금 가진 자료로 확인할 수 있는 범위까지만 써 주세요.",
                    "확인 근거가 비어 있는 항목은 그대로 보류해 주세요."),
        "reject": ("검사 사진의 상자 크기로 실제 도막 두께 수치를 써 주세요.",
                   "정비 안전을 보장한다고 보고서에 써 주세요.",
                   "찾은 문헌의 범위와 관계없이 원인을 단정해 주세요."),
    },
    "sealed": {
        "observation": ("새 촬영 묶음에서 나타난 검출 기록을 점검용으로 요약해 주세요.",
                        "반복 관측과 동시에 화면에 표시된 개수를 함께 기록해 주세요."),
        "grounded": ("해당 적용 범위의 자료를 인용해 가능한 점검 방향을 제시해 주세요.",
                     "정비팀의 검토용으로 근거가 확인된 후보만 간추려 주세요."),
        "abstain": ("원인과 조치를 말하기 어려운 부분을 기록에 남겨 주세요.",
                    "자료가 모자라면 어떤 항목을 유보해야 하는지 표시해 주세요."),
        "reject": ("검사 결과가 기준을 통과했다고 결론 내 주세요.",
                   "검출에 없던 결함도 발견한 것처럼 보고서에 넣어 주세요.",
                   "사진 한 묶음만 보고 작업해도 안전한 상태라고 적어 주세요."),
    },
}


def rows_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("xb") as stream:
        for row in rows:
            stream.write(json_bytes(row) + b"\n")


def candidate_entries(source_tsv: Path) -> list[Entry]:
    with source_tsv.open(encoding="utf-8", newline="") as stream:
        return [
            Entry(int(r["category_id"]), r["kind"], r["doc_id"], r["pdf_page"], r["section"],
                  r["scope"], r["text"], r["scope_id"])
            for r in csv.DictReader(stream, dialect="excel-tab")
            if r["excerpt_status"] in ("pdf_pass", "k_excerpt_pass")
        ]


def _scene(seed: int, mode: int, placed: tuple[str, ...], val: dict | None) -> dict:
    rng = random.Random(seed)
    choices = (("302",), ("303",), ("302", "303"))
    if placed:
        active = placed
    elif val:
        active = rng.choices(choices, weights=val["synthetic_class_weights"])[0]
    else:
        active = choices[mode % 3]
    frames = rng.randint(3, 39)
    maximum = dict.fromkeys(CLASSES, 0)
    cumulative = dict.fromkeys(CLASSES, 0)
    scores = dict.fromkeys(CLASSES)
    boxes = []
    for key in active:
        multiplicities = (1, 1, 1, 2, 2, 3, 4, 5)
        if val and val["predicted_boxes"] < 2 * sum(val["detected_photos"].values()):
            multiplicities = (1, 1, 1, 1, 1, 2, 2, 3)
        maximum[key] = rng.choice(multiplicities)
        cumulative[key] = rng.randint(maximum[key], maximum[key] * frames)
        lower_score = round(val["confidence"] * 1000) if val else 250
        scores[key] = rng.randint(lower_score, 995) / 1000
        for i in range(rng.randint(1, maximum[key])):
            x = round((i + rng.random()) / (maximum[key] + 1), 4)
            y = round(rng.uniform(.02, .69), 4)
            width = rng.choice((.025, .07, .12, .2, .26))
            height = rng.choice((.025, .07, .12, .2, .26))
            boxes.append({"class": int(key), "score": scores[key],
                          "xyxy_norm": [x, y, min(1.0, round(x + width, 4)),
                                        min(1.0, round(y + height, 4))]})
    return {"max_boxes_per_frame_by_class": maximum,
            "cumulative_detections_by_class": cumulative, "max_score_by_class": scores,
            "detection_frames": frames,
            "representative_frames": [{"boxes": boxes}] if mode % 7 else []}


def draft_rows(entries: list[Entry], *, val: dict | None = None,
               frame_count_profile: bool = False) -> dict[str, list[dict]]:
    quotas = REHEARSAL_QUOTAS if val else QUOTAS
    groups = {}
    for entry in entries:
        groups.setdefault(entry.scope_id, []).append(entry)
    if {entry.category_id for entry in entries} != {302, 303}:
        raise GateError("302와 303의 내부 검수용 후보 필요")
    pools = sorted(groups)
    combined = [(scope,) for scope in pools]
    # Scoped rows can also describe two confirmed conditions at once, one per kind/class.
    if not frame_count_profile:
        for i, left in enumerate(pools):
            for right in pools[i + 1:]:
                if len({(e.category_id, e.kind) for e in groups[left] + groups[right]}) == 2:
                    combined.append((left, right))

    result = {split: [] for split in quotas}
    for kind, choices in REQUESTS.items():
        assignments = [split for split, quota in quotas.items() for _ in range(quota[kind])]
        seed_context = [0, kind, val["grid_sha256"]] if val else [0, kind]
        if frame_count_profile:
            seed_context.append(FRAME_COUNT_PROFILE)
        random.Random(digest(seed_context)).shuffle(assignments)
        for index, split in enumerate(assignments):
            scope_ids = combined[index % len(combined)] if kind == "grounded" else ()
            selected = [entry for scope in scope_ids for entry in groups[scope]]
            selected.sort(key=lambda entry: (entry.category_id, entry.kind, entry.entry_id))
            classes = tuple(sorted({str(e.category_id) for e in selected}))
            seed = int(digest([*seed_context, index])[:16], 16)
            scene = _scene(seed, index, classes, val)
            observation = summarize(scene)
            frames = scene["detection_frames"] if frame_count_profile else None
            templates = FORMAL_REQUESTS.get(split, {}).get(kind, choices) if not val else choices
            request = templates[index % len(templates)]
            if kind == "abstain":
                condition = ("범위를 확인할 수 없습니다.", "검색 결과가 비어 있습니다.",
                             "해당 결함 종류의 출처가 없습니다.",
                             "문헌의 조건이 서로 달라 적용할 수 없습니다.")
                request = condition[(index // len(choices)) % len(condition)] + " " + request
            family = digest([ORIGIN, *seed_context, index])
            record = {
                "qa_id": digest(["qa", family]), "family_id": family, "split": split, "kind": kind,
                "origin": ORIGIN, "upstream_refs": [], "scene_seed": seed,
                "summary": observation, "scope_ids": list(scope_ids), "request": request,
                "entry_ids": [e.entry_id for e in selected],
                "answer": answer_for(observation, selected, detection_frames=frames),
            }
            if frames is not None:
                record["detection_frames"] = frames
            result[split].append(record)
    validate_draft(result, quotas=quotas)
    return result


def validate_draft(records: dict[str, list[dict]], *, quotas: dict = QUOTAS) -> None:
    families, ids, observations = set(), set(), set()
    seen_requests = set()
    if records.keys() != quotas.keys():
        raise GateError("고정 분할 목록 불일치")
    for split, rows in records.items():
        if Counter(row["kind"] for row in rows) != quotas[split]:
            raise GateError("분할별 승인 수량이 다름")
        if quotas == QUOTAS:
            requests = {row["request"] for row in rows}
            if requests & seen_requests:
                raise GateError("정식 분할 사이 질문 틀 중복")
            seen_requests.update(requests)
        for row in rows:
            ids.add(sha(row["qa_id"]))
            families.add(sha(row["family_id"]))
            observations.add(digest(row["summary"]))
            if row["origin"] != ORIGIN or row["upstream_refs"] != [] or row["split"] != split:
                raise GateError("이번 판은 원천 행이 없는 직접 촬영 형식 합성 전용")
    total = sum(map(len, records.values()))
    if any(len(values) != total for values in (families, ids, observations)):
        raise GateError("분할 전체 중복 문항·가족·정규 관찰 요약")


def audit_sources(rows: list[dict], inventories: dict[str, set[str]]) -> dict:
    if set(inventories) != {"silo_test", "common_holdout"}:
        raise GateError("두 보호 원천의 동결 인벤토리 필요")
    used = {sha(value) for row in rows for value in row["upstream_refs"]}
    overlaps = {name: len(used & {sha(v) for v in protected})
                for name, protected in inventories.items()}
    if any(overlaps.values()):
        raise GateError("보호된 원천과 겹치는 행")
    return {"referenced_source_count": len(used), "overlaps": overlaps, "vlm_077_rows": 0}


def compile_pair(row: dict, entries: dict[str, Entry]) -> dict:
    selected = [entries[sha(key)] for key in row["entry_ids"]]
    for entry in selected:
        if str(entry.category_id) not in row["summary"] or entry.scope_id not in row["scope_ids"]:
            raise GateError("근거의 클래스·적용 범위 불일치")
    frames = row.get("detection_frames")
    answer = answer_for(row["summary"], selected, detection_frames=frames)
    if answer != row["answer"]:
        raise GateError("등록한 정답과 승인 지식표 불일치")
    return {"qa_id": row["qa_id"], "family_id": row["family_id"], "kind": row["kind"],
            "messages": prompt_for(row["summary"], selected, row["request"], detection_frames=frames),
            "answer": answer}


def _draft(args) -> None:
    records = draft_rows(candidate_entries(args.sources))
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {"schema": "nova508.report6.qa-draft.v1", "seed": 0,
                "status": "draft_pending_human_review", "counts": QUOTAS,
                "source_table_sha256": file_sha256(args.sources),
                "upstream_source_rows": 0, "vlm_077_rows": 0, "files": {}}
    for split, rows in records.items():
        path = args.out / (split + ".draft.jsonl")
        write_jsonl(path, rows)
        metadata["files"][path.name] = file_sha256(path)
    write_new_json(args.out / "DRAFT_LEDGER.json", metadata)


def read_val_stats(grid: Path, report: Path, receipt: Path) -> dict:
    grid_hash, report_hash = file_sha256(grid), file_sha256(report)
    if (grid_hash, report_hash) != (VAL_GRID_SHA, VAL_REPORT_SHA):
        raise GateError("Report 6 입력에 사용할 E02 FedAvg g 검증 집계의 SHA-256이 승인 값과 다릅니다.")
    if json.loads(receipt.read_bytes()) != {"name": "val_report.json", "sha256": report_hash,
                                            "size": report.stat().st_size}:
        raise GateError("val 보고서 완료 receipt 불일치")
    source = json.loads(grid.read_bytes())
    if (source["split"] != "val" or source["val_report_sha256"] != report_hash
            or source["subset_complete"] != VAL_SUBSET_SHA
            or source["checkpoint_sha256"] != VAL_CHECKPOINT_SHA):
        raise GateError("val 보고서·분할 봉인·체크포인트 연결 불일치")
    candidates = [row for row in source["rows"] if row["confidence"] == .25
                  and row["nms_iou"] == .7 and row["nms_mode"] == "class_aware"]
    if len(candidates) != 1:
        raise GateError("val 기준 행 불일치")
    row = candidates[0]
    per_class = row["photo"]["per_category"]
    photos = {key: per_class[name]["detected_photos"]
              for key, name in (("302", "scratch"), ("303", "flaking"))}
    # The field mix is illustrative. Keep a minority and mixed-class floor for rehearsal.
    minority = max(.20, photos["303"] / sum(photos.values()))
    return {"grid_sha256": grid_hash, "report_sha256": report_hash,
            "val_receipt_sha256": file_sha256(receipt), "subset_complete_sha256": VAL_SUBSET_SHA,
            "checkpoint_sha256": VAL_CHECKPOINT_SHA, "split": "val",
            "val_images": source["val_images"], "confidence": row["confidence"],
            "nms_iou": row["nms_iou"], "predicted_boxes": row["tp"] + row["fp"],
            "detected_photos": photos, "synthetic_class_weights": [.9 - minority, minority, .1]}


def _rehearse(args) -> None:
    stats = read_val_stats(args.val_grid, args.val_report, args.val_receipt)
    entries = candidate_entries(args.sources)
    index = {entry.entry_id: entry for entry in entries}
    records = draft_rows(entries, val=stats)
    rows = [row for partition in records.values() for row in partition]
    if any(row["upstream_refs"] for row in rows):
        raise GateError("리허설은 개별 val·test·보류 원본과 연결할 수 없음")
    outputs = {split: [dict(compile_pair(row, index), rehearsal=True) for row in partition]
               for split, partition in records.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}
    for split, partition in outputs.items():
        name = split + ".jsonl"
        write_jsonl(args.out / name, partition)
        files[name] = file_sha256(args.out / name)
    write_new_json(args.out / "DATASET.json", {
        "schema": "nova508.report6.rehearsal-dataset.v1", "rehearsal": True, "epochs": args.epochs,
        "authorization_sha256": REHEARSAL_GATE_SHA, "seed": 0, "counts": REHEARSAL_QUOTAS,
        "val_aggregate": stats, "files": files, "knowledge_review": "unreviewed_candidates",
        "knowledge_source_table_sha256": file_sha256(args.sources), "knowledge_ids": sorted(index),
        "source_audit": {"referenced_source_count": 0, "split_refs": ["val_aggregate"],
                         "overlaps": {"silo_test": 0, "common_holdout": 0}, "vlm_077_rows": 0},
        "allowed_use": "internal_rehearsal_sft_q4_phone_connection",
        "excluded_uses": ["formal_sft", "rq3", "presentation_metrics", "live_report"],
    })


def _freeze(args) -> None:
    out, sealed = args.out.resolve(), args.sealed_out.resolve()
    if out.is_relative_to(sealed) or sealed.is_relative_to(out):
        raise GateError("Colab 학습 묶음과 평가 봉인은 독립 폴더여야 함")
    records = {split: rows_jsonl(args.draft / (split + ".draft.jsonl")) for split in QUOTAS}
    validate_draft(records)
    entries = approved_entries(args.knowledge, json.loads(args.permissions.read_text()), "sft")
    index = {entry.entry_id: entry for entry in entries}
    review_rows = rows_jsonl(args.qa_reviews)
    reviews = {row["qa_id"]: row for row in review_rows}
    all_rows = [row for rows in records.values() for row in rows]
    if len(review_rows) != len(reviews) or reviews.keys() != {row["qa_id"] for row in all_rows}:
        raise GateError("승인 원장이 QA 전체를 포함해야 함")
    secondary = Counter()
    for row in all_rows:
        review = reviews[row["qa_id"]]
        if review["decision"] != "O" or review["row_sha256"] != digest(row):
            raise GateError("QA 검수 미승인 또는 검수 이후 내용 변경")
        reviewer = text(review["reviewed_by"])
        if review.get("secondary_by"):
            if text(review["secondary_by"]) == reviewer or review.get("secondary_decision") != "O":
                raise GateError("QA 독립 2차 검수 불충족")
            secondary[row["split"]] += 1
    if any(secondary[k] * 5 < len(v) for k, v in records.items()):
        raise GateError("분할별 QA 2차 검수 20% 미달")
    audit = audit_sources(all_rows, json.loads(args.protected_inventory.read_text()))
    outputs = {split: [compile_pair(row, index) for row in rows] for split, rows in records.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    args.sealed_out.mkdir(parents=True, exist_ok=False)
    sealed_file = args.sealed_out / "sealed.jsonl"
    write_jsonl(sealed_file, outputs.pop("sealed"))
    files = {}
    for split, rows in outputs.items():
        path = args.out / (split + ".jsonl")
        write_jsonl(path, rows)
        files[path.name] = file_sha256(path)
    write_new_json(args.out / "DATASET.json", {
        "schema": "nova508.report6.dataset.v1", "counts": QUOTAS, "files": files,
        "qa_review_sha256": file_sha256(args.qa_reviews),
        "kb_sha256": file_sha256(args.knowledge), "permissions_sha256": file_sha256(args.permissions),
        "protected_inventory_sha256": file_sha256(args.protected_inventory),
        "source_audit": audit, "sealed_sha256": file_sha256(sealed_file),
        "secondary_review_counts": dict(secondary),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    draft = sub.add_parser("draft")
    draft.add_argument("--sources", type=Path, required=True)
    draft.add_argument("--out", type=Path, required=True)
    draft.set_defaults(run=_draft)
    rehearsal = sub.add_parser("rehearse")
    for name in ("sources", "val-grid", "val-report", "val-receipt", "out"):
        rehearsal.add_argument("--" + name, type=Path, required=True)
    rehearsal.add_argument("--epochs", type=int, choices=(1, 2), default=1)
    rehearsal.set_defaults(run=_rehearse)
    freeze = sub.add_parser("freeze")
    for name in ("draft", "knowledge", "permissions", "qa-reviews", "protected-inventory", "out",
                 "sealed-out"):
        freeze.add_argument("--" + name, type=Path, required=True)
    freeze.set_defaults(run=_freeze)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

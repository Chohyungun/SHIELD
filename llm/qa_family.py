"""합성 메타데이터로 QA 가족을 나눈다. 원문과 실제 QA 파일은 받지 않는다."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from llm.approval import GateError, write_new_json

QUOTAS = {"train": 525, "val": 75, "eval": 150}
# 시험용 승인 열이다. 실제 승인표의 형식을 정하지 않는다.
K_COLUMNS = ("entry_id", "approval_status", "sft_allowed", "rag_allowed", "review_status",
             "rights_basis", "approval_ref")


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def _id(value) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise GateError("빈 식별자/공백 식별자는 가족을 확인할 수 없음")
    return unicodedata.normalize("NFC", value).casefold().replace("\\", "/")


def _sha(value) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise GateError("출처 sha256 누락/형식 오류")
    return value


def v_source(rec: dict, *, jsonl_sha256: str, row_number: int) -> dict:
    """시각 선별 코드의 공개 필드만 읽어 텍스트 없는 출처로 투영한다. 파일 I/O 없음."""
    if (rec.get("schema") != "nova508-diag-label-v1"
            or rec.get("split") not in ("train", "val", "unselected")
            or rec.get("review", {}).get("status") not in ("accepted", "edited")
            or rec.get("validation", {}).get("schema_ok") is not True
            or rec.get("validation", {}).get("forbidden_hits") != []):
        raise GateError("V 출처 분할/전수 검수/스키마 승인 조건 미충족")
    if type(row_number) is not int or row_number < 1:
        raise GateError("V JSONL 행 번호 필요")
    return {"origin": "vlm_077", "source_file_sha256": _sha(jsonl_sha256),
            "source_row": row_number, "source_record_id": _id(rec["record_id"]),
            "source_split": rec["split"], "image_key": _id(rec["image_key"]),
            "image_sha256": _sha(rec["image_sha256"]), "group_id": _id(rec["group_id"]),
            "prompt_sha256": _sha(rec["prompt_sha256"]),
            "response_raw_sha256": _sha(rec["response_raw_sha256"]),
            "human_review_status": rec["review"]["status"], "schema_ok": True, "forbidden_hits": []}


def k_source(row: dict, *, table_sha256: str) -> dict:
    """시험용 승인 열에서 합성 출처 정보를 만든다. 실제 승인표로 사용하지 않는다."""
    if (not set(K_COLUMNS) <= row.keys() or row["approval_status"] != "approved"
            or row["sft_allowed"] is not True
            or type(row["rag_allowed"]) is not bool
            or row["review_status"] not in ("accepted", "edited")):
        raise GateError("K 승인표 가정 열/학습 허가/사람 검수 미충족")
    return {"origin": "knowledge_k", "source_record_id": _id(row["entry_id"]),
            "source_split": "not_image", "source_file_sha256": _sha(table_sha256),
            "approval_ref": _id(row["approval_ref"]), "rights_basis": _id(row["rights_basis"]),
            "human_review_status": row["review_status"], "sft_allowed": True,
            "rag_allowed": row["rag_allowed"], "approval_status": "approved"}


def _links(row: dict) -> set[tuple[str, str]]:
    if row.get("synthetic") is not True:
        raise GateError("QA 묶음 생성에는 합성 메타데이터만 사용할 수 있습니다.")
    _id(row["qa_id"])
    result = set()
    for field in ("event_ids", "description_variant_ids"):
        if not isinstance(row.get(field), list) or not row[field]:
            raise GateError("사건/설명 변형 가족 식별자가 필요함")
        result.update((field, _id(value)) for value in row[field])
    if not isinstance(row.get("sources"), list) or not row["sources"]:
        raise GateError("출처가 없는 QA는 분할하지 않음")
    for source in row["sources"]:
        _id(source["source_record_id"])
        _sha(source["source_file_sha256"])
        if source["origin"] == "vlm_077":
            # 어댑터를 거치지 않고 받은 메타데이터에도 같은 검사를 적용한다.
            if (source.get("source_split") not in ("train", "val", "unselected")
                    or source.get("human_review_status") not in ("accepted", "edited")
                    or source.get("schema_ok") is not True or source.get("forbidden_hits") != []
                    or type(source.get("source_row")) is not int or source["source_row"] < 1):
                raise GateError("시각 선별 원천 분할/검수/행 참조 오류")
            _sha(source["prompt_sha256"])
            result.update((key, _id(source[key])) for key in ("image_key", "group_id"))
            result.add(("image_sha256", _sha(source["image_sha256"])))
            result.add(("v_record", _id(source["source_record_id"])))
            result.add(("v_response", _sha(source["response_raw_sha256"])))
        elif source["origin"] == "knowledge_k":
            if (source.get("source_split") != "not_image" or source.get("sft_allowed") is not True
                    or source.get("approval_status") != "approved"
                    or type(source.get("rag_allowed")) is not bool
                    or source.get("human_review_status") not in ("accepted", "edited")):
                raise GateError("K 학습 허가/검수 메타데이터 오류")
            _id(source["approval_ref"])
            _id(source["rights_basis"])
            # 같은 지식을 인용해도 서로 다른 사건은 따로 둔다.
        elif source["origin"] != "synthetic" or source.get("source_split") != "synthetic":
            raise GateError("미확인 유래/원천 분할 (test·holdout 포함)")
    return result


def _allocate(families: list[dict], quotas: dict[str, int]) -> dict[str, str]:
    """가족별 train/val/eval의 공동 DP. 탐욕적 eval 선점으로 val 해를 놓치지 않는다."""
    if sum(f["size"] for f in families) != sum(quotas.values()):
        raise GateError("검수 후 QA 수가 정확한 할당 합계와 다름")
    parents = {(0, 0): None}
    target = (quotas["eval"], quotas["val"])
    ordered = sorted(families, key=lambda f: (digest([0, f["family_id"]]), f["family_id"]))
    for index, family in enumerate(ordered):
        size = family["size"]
        for before in list(parents):
            e, v = before
            options = [(e, v + size, "val")]
            if "eval" in family["eligible_splits"]:
                options.append((e + size, v, "eval"))
            for ne, nv, split in options:
                after = (ne, nv)
                if ne <= target[0] and nv <= target[1] and after not in parents:
                    parents[after] = (before, index, split)
        if target in parents:
            break
    if target not in parents:
        raise GateError("가족 보존·V 평가 제외 조건으로 정확한 525/75/150 분할 불가능")
    assignments = {f["family_id"]: "train" for f in ordered}
    current = target
    while parents[current] is not None:
        current, index, split = parents[current]
        assignments[ordered[index]["family_id"]] = split
    return assignments


def split_synthetic(rows: list[dict], *, seed: int = 0) -> dict:
    if type(seed) is not int or seed != 0:
        raise GateError("QA 분할에는 고정 시드 0을 사용합니다.")
    rows = sorted(rows, key=lambda row: _id(row["qa_id"]))
    ids = [_id(row["qa_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise GateError("중복 QA 식별자")
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, row in enumerate(rows):
        for link in sorted(_links(row)):
            if link in owner:
                parent[root(i)] = root(owner[link])
            else:
                owner[link] = i
    components = defaultdict(list)
    for i, row in enumerate(rows):
        components[root(i)].append(row)
    families = []
    by_qa = {}
    for members in components.values():
        qa_ids = [r["qa_id"] for r in members]
        family_id = "SYN-family-" + digest(qa_ids)
        origins = sorted({s["origin"] for r in members for s in r["sources"]})
        families.append({"family_id": family_id, "qa_ids": qa_ids, "size": len(members),
                         "origins": origins, "eligible_splits": ["train", "val"] +
                         ([] if "vlm_077" in origins else ["eval"])})
        by_qa.update((r["qa_id"], family_id) for r in members)
    families.sort(key=lambda f: f["family_id"])
    assignments = _allocate(families, QUOTAS)
    output = [{"qa_id": r["qa_id"], "family_id": by_qa[r["qa_id"]],
               "qa_split": assignments[by_qa[r["qa_id"]]],
               "source_splits": sorted({s["source_split"] for s in r["sources"]}),
               "sources": r["sources"]} for r in rows]
    counts = dict(Counter(r["qa_split"] for r in output))
    if counts != QUOTAS:
        raise GateError("분할 결과 할당 불일치")
    return {"schema": "nova508.llm.synthetic-qa-family-split.v1", "seed": seed,
            "scope": "synthetic_metadata_only_no_qa_generation", "input_sha256": digest(rows),
            "quotas": QUOTAS, "counts": counts, "families": families, "rows": output}


def synthetic_fixture() -> list[dict]:
    """150가족×5. 30가족은 V 모사; 나머지는 K 모사. 질문·답변 생성은 없다."""
    rows = []
    for family in range(150):
        name = f"SYN-{family:03d}"
        if family < 30:
            rec = {"schema": "nova508-diag-label-v1", "record_id": name + "-record",
                   "image_key": name + ".jpg", "image_sha256": digest([name, "image"]),
                   "group_id": name + "-capture", "split": ("train", "val", "unselected")[family % 3],
                   "prompt_sha256": digest("SYN-common-prompt"),
                   "response_raw_sha256": digest([name, "response"]),
                   "review": {"status": "accepted"},
                   "validation": {"schema_ok": True, "forbidden_hits": []}}
            source = v_source(rec, jsonl_sha256=digest("SYN-V-jsonl"), row_number=family + 1)
        else:
            source = k_source({"entry_id": "SYN-shared-knowledge", "approval_status": "approved",
                               "sft_allowed": True, "rag_allowed": True, "review_status": "accepted",
                               "rights_basis": "SYN-not-a-license", "approval_ref": "SYN-mock-review"},
                              table_sha256=digest("SYN-K-not-an-actual-approval-table"))
        for variant in range(5):
            rows.append({"synthetic": True, "qa_id": f"{name}-QA-{variant}",
                         "event_ids": [name + "-event"],
                         "description_variant_ids": [name + "-variant-family"], "sources": [source]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="내장 합성 750개 메타데이터만 분할")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = synthetic_fixture()
    write_new_json(args.out / "SYNTHETIC_INPUT.json", rows)
    write_new_json(args.out / "SYNTHETIC_SPLIT.json", split_synthetic(rows))


if __name__ == "__main__":
    main()

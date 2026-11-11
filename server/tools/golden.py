"""골든 이벤트(X1) — 학습 모듈의 golden_detections_v0.json(모델 출력 → 경계 어댑터 결과) 을 검출 목록으로 담은
고정 이벤트를 만든다. 데이터 · 학습 · 모바일 · 서버 가 같은 fixture 로 (model_id, model_version, artifact_sha256,
class_map_version) 과 검출(원본 픽셀 xywh) 보존을 시험한다.

    python -m server.tools.golden            # 대역 입력(stand-in) 으로 golden_event_v0.json 을 다시 만든다

입력 꼴 두 가지를 읽는다(1026a):
- 학습 모듈의 실제 형식(configs/train/golden_detections_v0.json): {model_io_version, synthetic, …, cases[]},
  case = {name, image_wh, input_wh, identifiers, class_map_version, precision, postprocess,
  expected_record{…, detections[{det_index, aihub_id, score, bbox_xywh}]}}. 이벤트에는 expected_record 를
  담는다. case 의 식별자 · 크기 · 후처리가 expected_record 와 어긋나면 ValueError(학습 파일은 고치지 않고 보고).
- 서버 의 대역 입력(단일 레코드 {model, image, postprocess, detections}) — stand-in 전용.
학습 모듈 golden 에는 이미지 지문 · 실행기 정보가 없어 이벤트에는 합성 자리값을 넣는다(sha256("golden-image:<name>"),
runtime "golden", delegate "cpu"). 대조 대상이 아닌 필드다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from pathlib import Path

from server.canonical import body_digest
from server.config import REPO_ROOT
from server.schemas.event_v0 import parse_event

VECTORS = Path(__file__).resolve().parent.parent / "schemas" / "vectors"
STAND_IN_PATH = VECTORS / "golden_detections_v0.stand_in.json"
GOLDEN_EVENT_PATH = VECTORS / "golden_event_v0.json"
GOLDEN_META_PATH = VECTORS / "golden_event_v0.meta.json"
# 정본 위치는 학습 모듈이 configs/train/model_io_v0.yaml 의 golden 키로 공표한다(지금 configs/train/).
B_GOLDEN_CANDIDATES = (
    REPO_ROOT / "configs" / "train" / "golden_detections_v0.json",
    REPO_ROOT / "training" / "golden" / "golden_detections_v0.json",
)
GOLDEN_EVENT_ID = "6f1d2c3b-0000-4000-8000-000000000001"
REQUIRED = ("model", "image", "postprocess", "detections")
# 검출 대조 허용오차 — C1 규칙(export/configs/tolerances_v0.yaml phone 표, provisional):
# fp32 는 정규화 반올림 단위까지 같아야 하고(좌표 0.0005 px · 점수 5e-7), fp16 은 cpu_fp16 의
# max|Δ|/max|ref| ≤ 1e-3, int8 은 주 산출물(float I/O) 기준 int8_float_io ≤ 2e-2.
# 정수 I/O 의 양자화 step 규칙은 원출력 대조용이라 레코드 대조에 쓰지 않는다.
TOLERANCE = {"fp32": None, "fp16": 1.0e-3, "int8": 2.0e-2}
FP32_ABS = {"bbox": 5e-4, "score": 5e-7}


def find_b_golden() -> Path | None:
    return next((p for p in B_GOLDEN_CANDIDATES if p.exists()), None)


def _case_from_b(c: dict) -> dict:
    rec = c["expected_record"]
    ident = c["identifiers"]
    checks = {
        "model_id": ident["model_id"], "model_version": ident["model_version"],
        "artifact_sha256": ident["artifact_sha256"],
        "class_map_version": c["class_map_version"], "precision": c["precision"],
        "image_wh": c["image_wh"], "input_wh": c["input_wh"], "postprocess": c["postprocess"],
    }
    for k, v in checks.items():
        if rec.get(k) != v:
            raise ValueError(f"case {c['name']!r}: expected_record.{k}={rec.get(k)!r} 가 case 값 "
                             f"{v!r} 와 다르다(학습 모듈 golden 계약 불일치 — 보고 대상)")
    pp = rec["postprocess"]
    w, h = rec["image_wh"]
    return {
        "name": c["name"],
        "image_wh": [w, h],
        "model": {
            "model_id": rec["model_id"], "model_version": rec["model_version"],
            "artifact_sha256": rec["artifact_sha256"], "precision": rec["precision"],
            "input_size": list(rec["input_wh"]), "runtime": "golden", "delegate": "cpu",
            "class_map_version": rec["class_map_version"],
        },
        "image": {"sha256": hashlib.sha256(f"golden-image:{c['name']}".encode()).hexdigest(),
                  "width": w, "height": h, "content_type": "image/jpeg", "bytes": 1},
        "postprocess": {"score_threshold": pp["conf"], "nms_iou": pp["iou"],
                        "max_det": pp["max_det"]},
        "detections": [
            {"class_index": d["det_index"], "category_id": d["aihub_id"], "score": d["score"],
             "bbox_xywh": list(d["bbox_xywh"])}
            for d in rec["detections"]
        ],
    }


def load_cases(path: Path) -> list[dict]:
    """두 형식 모두 case 목록으로 돌려준다(대역 입력은 case 1개)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if "cases" in doc:
        if not isinstance(doc["cases"], list) or not doc["cases"]:
            raise ValueError(f"{path}: cases 가 비어 있다")
        return [_case_from_b(c) for c in doc["cases"]]
    missing = [k for k in REQUIRED if k not in doc]
    if missing:
        raise ValueError(f"{path}: 필드 없음 {missing}")
    one = {k: doc[k] for k in REQUIRED}
    one["name"] = "stand_in"
    one["image_wh"] = [doc["image"]["width"], doc["image"]["height"]]
    return [one]


def load_detections(path: Path) -> dict:
    """대역 입력(단일 레코드) 전용 — golden_event_v0.json 재생성에 쓴다."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in doc]
    if missing:
        raise ValueError(f"{path}: 필드 없음 {missing}")
    return {k: doc[k] for k in REQUIRED}


def assert_detections_match(expected: list[dict], got: list[dict], precision: str) -> None:
    """순서 · 클래스는 같아야 하고, 좌표 · 점수는 precision 별 허용오차 안이어야 한다(AssertionError)."""
    assert len(got) == len(expected), f"검출 수 {len(got)} ≠ {len(expected)}"
    for i, (e, g) in enumerate(zip(expected, got, strict=True)):
        assert (g["class_index"], g["category_id"]) == (e["class_index"], e["category_id"]), \
            f"#{i} 클래스 다름: {g} vs {e}"
    tol = TOLERANCE[precision]
    for group, key in (("bbox", "bbox_xywh"), ("score", "score")):
        ev = [v for e in expected for v in (e[key] if group == "bbox" else [e[key]])]
        gv = [v for g in got for v in (g[key] if group == "bbox" else [g[key]])]
        if not ev:
            continue
        diff = max(abs(a - b) for a, b in zip(ev, gv, strict=True))
        if tol is None:
            assert diff <= FP32_ABS[group], f"fp32 {group} 차 {diff} > {FP32_ABS[group]}"
        else:
            ref = max(abs(v) for v in ev) or 1.0
            assert diff / ref <= tol, f"{precision} {group} 정규화 최대 차 {diff / ref:.3g} > {tol}"


def build_golden_event(dets: dict) -> dict:
    return {
        "schema_version": "nova508.inspection_event.v0",
        "event_id": GOLDEN_EVENT_ID if dets.get("name", "stand_in") == "stand_in" else str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"nova508-golden:{dets['name']}")),
        "data_origin": "synthetic",
        "site": {"site_id": "silo-1", "kind": "virtual"},
        "device": {"device_id": "dev-golden", "model": None, "app_version": None},
        "capture": {
            "captured_at": "2026-11-20T14:00:00.000+09:00",
            "source": "synthetic",
            "project_id": None,
            "block_id": None,
            "zone_id": "GOLDEN-Z00",
            "frame_index": 0,
            "media_ref": None,
            "source_ref": f"golden-{dets.get('name', 'stand_in')}" if "name" in dets else "golden-0000",
        },
        "image": dict(dets["image"]),
        "model": dict(dets["model"]),
        "postprocess": dict(dets["postprocess"]),
        "detections": [dict(d) for d in dets["detections"]],
        "hold": {"flag": False, "reasons": []},
        "transfer": {"policy": "metadata", "uploads": []},
        "device_timings_ms": None,
        "measurement": None,
        "delivery": {"attempt": 1, "sent_at": "2026-11-20T14:00:00.500+09:00", "mode": None},
    }


def golden_event_text(dets: dict) -> str:
    return json.dumps(build_golden_event(dets), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="골든 이벤트 golden_event_v0.json 을 만든다")
    ap.add_argument("--input", type=Path, default=STAND_IN_PATH)
    args = ap.parse_args(argv)
    dets = load_detections(args.input)
    text = golden_event_text(dets)
    _, body_sha = body_digest(parse_event(text.encode()))  # 계약 위반이면 여기서 멈춘다
    GOLDEN_EVENT_PATH.write_text(text, encoding="utf-8")
    meta = {
        "source": "stand_in" if args.input.resolve() == STAND_IN_PATH.resolve() else "b_golden",
        "input_path": str(args.input.resolve().relative_to(REPO_ROOT)),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "golden_event_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "body_sha256": body_sha,
    }
    GOLDEN_META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

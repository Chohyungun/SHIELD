"""학습 → 변환 인계: 보고 체크포인트를 변환기(export.cli convert, model.kind=checkpoint)가 읽는 꼴로 쓴다.

- result.json 의 selection.reported(= E01 last) 체크포인트를 파일 sha256 · model_state sha256 으로 대조한 뒤 연다.
- 출력은 ultralytics 저장 꼴 {"model": float DetectionModel, "ema": None, "nova508": 출처} 하나와 같은 이름의
  .json(출처 · sha) 이다. 새 파일만 쓴다(있으면 거부).
- --image-dirs 를 주면 모바일 의 보정 · 대조 입력 폴더(<out>/train/images, <out>/val/images)를 만든다. 원본은 복사하지
  않고 가져온 서브셋 이미지로의 심볼릭 링크만 둔다. train 은 실행 설정의 train(제외 목록 반영), val 은 사일로 val.
  test · holdout 은 열지 않는다(평가 자산 격리).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from training.checkpoint import model_state_sha256, read_checkpoint
from training.config import LossCfg, load_config
from training.data import load_index, select
from training.hashing import sha256_file
from training.model import build_model
from training.paths import check_data_source


def convert_reported(result_path: Path, work: Path, out: Path) -> dict:
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    if result.get("status") != "complete":
        raise ValueError(f"완료되지 않은 실행: {result.get('status')}")
    rep = result["selection"]["reported"]
    ckpt = Path(work) / "checkpoints" / result["run_id"] / rep["checkpoint"]["name"]
    if sha256_file(ckpt) != rep["checkpoint"]["sha256"]:
        raise ValueError(f"체크포인트 sha256 이 result 와 다르다: {ckpt.name}")
    state = read_checkpoint(ckpt)["model_state"]
    if model_state_sha256(state) != rep["model_state_sha256"]:
        raise ValueError("model_state sha256 이 result 와 다르다")
    nc = len(result["inputs"]["det_classes"])
    model = build_model(result["arch"], nc, LossCfg(), 1)
    model.load_state_dict(state, strict=True)
    model = model.float().eval()
    source = {
        "run_id": result["run_id"],
        "arm": result["arm"],
        "seed": result["seed"],
        "round": rep["round"],
        "selection_rule": result["selection"]["report"],
        "checkpoint": rep["checkpoint"],
        "model_state_sha256": rep["model_state_sha256"],
        "arch": result["arch"],
        "nc": nc,
        "det_classes": result["inputs"]["det_classes"],
        "subset_complete_sha256": result["inputs"]["subset_complete_sha256"],
        "code_commit": result["inputs"]["code_commit"],
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "xb") as f:
        torch.save({"model": model, "ema": None, "nova508": source}, f)
    info = {**source, "file": out.name, "sha256": sha256_file(out), "bytes": out.stat().st_size}
    with open(out.with_suffix(".json"), "x", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    return info


def link_image_dirs(
    configs: list[str], overrides: list[str], data_root: Path, approval: Path | None, out: Path
) -> dict:
    cfg = load_config(configs, overrides)
    check_data_source(data_root, approval)
    index = load_index(data_root, cfg.data.scheme, cfg.data.det_classes, cfg.data.train_exclude)
    counts = {}
    for split in ("train", "val"):
        d = Path(out) / split / "images"
        d.mkdir(parents=True, exist_ok=False)
        items = select(index, split, cfg.train_silos)
        for it in items:
            (d / it.image_key).symlink_to((index.root / it.rel_path).resolve())
        counts[split] = len(items)
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="학습 → 변환 인계(보고 체크포인트 · 보정/대조 폴더)"
    )
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="쓸 .pt 경로(새 파일)")
    ap.add_argument(
        "--image-dirs", type=Path, help="train/images · val/images 링크 폴더를 만들 곳(새 폴더)"
    )
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--data", type=Path)
    ap.add_argument("--approval", type=Path)
    a = ap.parse_args(argv)
    info = convert_reported(a.result, a.work, a.out)
    if a.image_dirs is not None:
        if not a.config or a.data is None:
            ap.error("--image-dirs 는 --config 와 --data 가 필요하다")
        info["image_dirs"] = link_image_dirs(a.config, a.set, a.data, a.approval, a.image_dirs)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()

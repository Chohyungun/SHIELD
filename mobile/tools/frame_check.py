"""프레임 규약 대조(1102a, D19 로 갱신): 앱이 모델에 넣은 프레임 크기와 검출 좌표가 EXIF 적용 프레임 기준인지 본다.

- 앱 쪽: 세션 frames.jsonl 의 src(w, h, ref) · dets(원본 픽셀 COCO xywh, score, class).
- 참조 쪽: Mac 에서 같은 이미지를 export.realdata.read_label_frame(EXIF 적용) → 같은 TFLite → export.nms 로 후처리.
- 기하 수정(검증 규칙) 전 앱 로그의 dets 는 공통 r 역변환 값이다. header 의 app.git_commit 으로 구별하고,
  수정 전후 로그를 섞어 대조하지 않는다.
- 판정: 크기가 EXIF 적용 프레임과 같고(한쪽만 회전했다면 w · h 가 뒤바뀐다), 점수 순 상위 검출끼리 IoU 가 기준 이상.
  리사이즈 보간이 달라(앱 Bitmap 쌍선형 vs PIL) 점수 · 좌표가 조금 다를 수 있어 IoU 로 본다.
"""

from __future__ import annotations

import json
from pathlib import Path


def app_frames(session_dir: str | Path) -> dict[str, dict]:
    """ref(파일명) → {"w", "h", "dets"}. 같은 이미지가 반복되면 첫 기록."""
    out: dict[str, dict] = {}
    for line in (Path(session_dir) / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        f = json.loads(line)
        src = f.get("src")
        if src and src.get("ref") and src["ref"] not in out:
            out[src["ref"]] = {"w": src["w"], "h": src["h"], "dets": f.get("dets", [])}
    return out


def iou_xywh(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _match(src: list[list[float]], dst: list[list[float]]) -> list[float]:
    """src 상자마다(점수 순) 같은 클래스의 아직 안 쓴 dst 상자 중 최대 IoU. 상자 = [x, y, w, h, score, cls]."""
    used: set[int] = set()
    out = []
    for d in src:
        best, bj = 0.0, None
        for j, e in enumerate(dst):
            if j in used or int(e[5]) != int(d[5]):
                continue
            v = iou_xywh(d[:4], e[:4])
            if v > best:
                best, bj = v, j
        if bj is not None:
            used.add(bj)
        out.append(best)
    return out


def compare(app: dict, ref_wh: tuple[int, int], ref_dets: list[dict], top_k: int = 5,
            iou_min: float = 0.9, conf: float = 0.25, margin: float = 0.1) -> dict:
    """app = app_frames()[ref], ref_dets = export.nms.postprocess_raw 결과.

    양방향으로 본다. 임계값 근처(score < conf + margin) 검출은 보간 차이로 한쪽에만 있을 수 있어 요구에서 뺀다.
    """
    size_ok = (app["w"], app["h"]) == tuple(ref_wh)
    a = sorted(app["dets"], key=lambda d: -d[4])
    r = sorted(([*d["bbox_xywh"], d["score"], d["class_index"]] for d in ref_dets), key=lambda d: -d[4])
    sure = conf + margin
    ref_to_app = _match([d for d in r if d[4] >= sure][:top_k], a)
    app_to_ref = _match([d for d in a if d[4] >= sure][:top_k], r)
    return {"size_ok": size_ok, "app_wh": [app["w"], app["h"]], "ref_wh": list(ref_wh),
            "n_app": len(a), "n_ref": len(r), "ref_to_app_iou": ref_to_app, "app_to_ref_iou": app_to_ref,
            "pass": size_ok and all(v >= iou_min for v in ref_to_app + app_to_ref)}


def reference(image: Path, tflite: Path) -> tuple[tuple[int, int], list[dict]]:
    """Mac 참조: EXIF 적용 프레임 → 같은 TFLite → nms.postprocess_raw(sidecar 임계값 · 좌표 단위)."""
    from export import manifest, nms, realdata, runners

    side = json.loads(tflite.with_suffix(".json").read_text(encoding="utf-8"))
    h, w = side["input"]["h"], side["input"]["w"]
    rgb, _ = realdata.read_label_frame(image)
    x, _ = realdata.letterbox_nchw(rgb, h, w)
    raw = runners.LiteRtRunner(tflite).run(x)[0]
    t = side["thresholds"]
    dets = nms.postprocess_raw(raw, conf=t["score"], iou=t["iou"], max_det=int(t["max_det"]),
                               src_w=rgb.shape[1], src_h=rgb.shape[0], dst_w=w, dst_h=h,
                               coords=manifest.output_coords(side["output"], side["sidecar_version"]))
    return (rgb.shape[1], rgb.shape[0]), dets


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m mobile.tools.frame_check")
    ap.add_argument("--session", required=True, help="회수한 세션 디렉터리")
    ap.add_argument("--image", required=True, help="폰에 넣은 것과 같은 이미지 또는 그 폴더(승인 경로)")
    ap.add_argument("--model", required=True, help="세션에 쓴 .tflite(옆에 sidecar)")
    ap.add_argument("--iou-min", type=float, default=0.9)
    ap.add_argument("--out", default=None, help="결과 JSON(폴더 모드)")
    a = ap.parse_args(argv)
    from export import realdata

    target = realdata.require_approved(a.image, realdata.load_approval(realdata.LOCAL_CONFIG))
    frames = app_frames(a.session)
    side = json.loads(Path(a.model).with_suffix(".json").read_text(encoding="utf-8"))
    paths = [target / n for n in sorted(frames) if (target / n).is_file()] if target.is_dir() else [target]
    if not paths or any(p.name not in frames for p in paths):
        raise SystemExit("세션에 해당 이미지 프레임 기록이 없다")
    results = {}
    for p in paths:
        wh, dets = reference(p, Path(a.model))
        results[p.name] = compare(frames[p.name], wh, dets, iou_min=a.iou_min, conf=side["thresholds"]["score"])
    n_pass = sum(r["pass"] for r in results.values())
    doc = {"session": Path(a.session).name, "model": Path(a.model).name, "images": len(results), "pass": n_pass,
           "size_ok": sum(r["size_ok"] for r in results.values()),
           "failed": {k: v for k, v in results.items() if not v["pass"]}}
    if a.out:
        Path(a.out).write_text(json.dumps({**doc, "results": results}, ensure_ascii=False, indent=1) + "\n",
                               encoding="utf-8")
    print(json.dumps(doc, ensure_ascii=False)[:2000])
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

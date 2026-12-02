"""기하 골든 v0.1(91eadbd 바이트 사본) 소비 시험 — Python 쪽(export/nms.py · export/realdata.py).

사본은 `mobile/app/src/test/resources/geometry_golden_v01.json` 한 벌이고 Kotlin 시험과 같이 읽는다. sha256 을 먼저
대조한다. 주장 경계: 기하만 본다(화소 보간 · 모델 출력 · 변환 · 양자화 정확도 · 실폰 동작이 아니다).
"""

from __future__ import annotations

import hashlib
import io
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from export import nms, realdata

GOLDEN = Path("mobile/app/src/test/resources/geometry_golden_v01.json")
GOLDEN_SHA256 = "c803ae7bd8b01cde3a91338d7fa1d82a71de6a99825536138a454ef98ae554f1"


def _load() -> dict:
    data = GOLDEN.read_bytes()
    assert hashlib.sha256(data).hexdigest() == GOLDEN_SHA256, "기하 골든 사본이 바뀌었다"
    return json.loads(data)


def _case_ids() -> list[str]:
    try:
        return [c["id"] for c in json.loads(GOLDEN.read_bytes())["cases"]]
    except (OSError, ValueError, KeyError):
        return ["<golden unreadable>"]


@pytest.fixture(scope="module")
def golden() -> dict:
    return _load()


def _hu3(v: float) -> float:
    """서버 정규화(HALF_UP 3자리) 흉내 — 앱 · export 는 사건 bbox 를 반올림하지 않는다."""
    return float(Decimal(repr(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def test_golden_sha256_first():
    assert hashlib.sha256(GOLDEN.read_bytes()).hexdigest() == GOLDEN_SHA256


@pytest.mark.parametrize("case_id", _case_ids())
def test_case(golden, case_id):
    c = next(x for x in golden["cases"] if x["id"] == case_id)
    tol = golden["tolerance"]["coords_abs_px"]
    ws, hs = c["stored_wh"]
    fw, fh = realdata.exif_applied_size(c["exif_orientation"], ws, hs)
    assert [fw, fh] == c["frame_wh"]
    iw, ih = c["input_wh"]
    lb = nms.letterbox_params(fw, fh, iw, ih)
    g = c["letterbox"]
    assert lb.r == g["r_binary64"]
    assert [lb.new_w, lb.new_h] == g["new_wh"]
    assert [lb.left, lb.top, lb.right, lb.bottom] == g["pad_ltrb"]
    inv = c["inverse"]
    if inv["input_xyxy"]:
        out = nms.unletterbox_xyxy(np.asarray(inv["input_xyxy"], np.float64), lb, fw, fh)
        assert np.max(np.abs(out - np.asarray(inv["expected_frame_xyxy"]))) <= tol
        retain = [nms.retained(b) for b in out]
        assert retain == inv["retain"]
        rec = [[_hu3(b[0]), _hu3(b[1]), _hu3(b[2] - b[0]), _hu3(b[3] - b[1])]
               for b, k in zip(out, retain) if k]
    else:
        assert inv["retain"] == []
        rec = []
    assert rec == inv["expected_record_xywh"]
    fwd = c["forward"]  # Python 은 roundtrip_box 에서 순방향을 쓰므로 필수
    if fwd["frame_xyxy"]:
        got = nms.letterbox_xyxy(np.asarray(fwd["frame_xyxy"], np.float64), lb, fw, fh)
        assert np.max(np.abs(got - np.asarray(fwd["expected_input_xyxy"]))) <= tol


@pytest.mark.parametrize("o", range(1, 9))
def test_orientation_map_pure(golden, o):
    om = golden["orientation_map"]
    (ws, hs), (x, y) = om["stored_wh"], om["point_xy"]
    e = next(e for e in om["orientations"] if e["exif_orientation"] == o)
    assert list(realdata.exif_applied_size(o, ws, hs)) == e["frame_wh"]
    assert list(realdata.exif_map(o, ws, hs, x, y)) == e["point_xy"]


def _marker_png(path: Path, ws: int, hs: int, x: int, y: int, orientation: int | None) -> Path:
    a = np.zeros((hs, ws, 3), np.uint8)
    a[y, x] = 255
    im = Image.fromarray(a)
    exif = Image.Exif()
    if orientation is not None:
        exif[realdata.EXIF_ORIENTATION] = orientation
    buf = io.BytesIO()
    im.save(buf, "PNG", exif=exif.tobytes())
    path.write_bytes(buf.getvalue())
    return path


@pytest.mark.parametrize("o", range(1, 9))
def test_read_label_frame_matches_orientation_map(golden, tmp_path, o):
    # 실제로 쓰는 해독 함수(Pillow exif_transpose)가 골든 방향표와 같은지 — 무손실 PNG 표지 화소로 본다.
    om = golden["orientation_map"]
    (ws, hs), (x, y) = om["stored_wh"], om["point_xy"]
    e = next(e for e in om["orientations"] if e["exif_orientation"] == o)
    rgb, raw = realdata.read_label_frame(_marker_png(tmp_path / f"o{o}.png", ws, hs, x, y, o))
    assert raw == o
    assert [rgb.shape[1], rgb.shape[0]] == e["frame_wh"]
    ys, xs = np.nonzero(rgb[:, :, 0])
    assert [int(xs[0]), int(ys[0])] == e["point_xy"] and len(xs) == 1


@pytest.mark.parametrize("o", [None, 0, 9])
def test_out_of_range_orientation_is_identity(tmp_path, o):
    # configs/train/model_io_v01.md의 EXIF 규칙대로 1~8 밖의 방향값은 저장 방향을 유지한다. 이 값은 골든에 없다.
    assert realdata.exif_applied_size(o, 5, 3) == (5, 3)
    assert realdata.exif_map(o, 5, 3, 1, 0) == (1, 0)
    rgb, raw = realdata.read_label_frame(_marker_png(tmp_path / "x.png", 5, 3, 1, 0, o))
    assert raw == o and rgb.shape[:2] == (3, 5) and rgb[0, 1, 0] == 255

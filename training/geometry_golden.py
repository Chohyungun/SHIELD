"""기하 골든 v0.1 생성기 · 독립 오라클(nova508.model_io/v0.1 §2 · §3 · §4, configs/train/model_io_v01.md).

기대값은 문서의 식만으로 계산한다. 구현(training.preprocess · training.postprocess)과 numpy · cv2 를
import 하지 않는다(시험 T2). 거꾸로 training/ · fl/ 의 다른 모듈도 이 모듈을 import 하지 않는다.

- 새 크기: 정본은 binary64 연산 순서다(검증 규칙). r = min(fl(W/w), fl(H/h)) → fl(n·r) → 동점 짝수
  반올림 → max(1, ·). fl(q) = float(Fraction) 는 CPython 에서 올바른 반올림이라 IEEE-754 binary64 연산을
  Fraction 위에서 그대로 흉내 낸다. 정확 유리수 크기도 함께 기록한다(binary64_tie 사례만 다르다).
- 좌표 · 유지 여부: 정확 유리수. JSON 에는 binary64 로 올바르게 반올림한 값과 "p/q" 문자열을 함께 쓴다.
- 레코드 xywh: 정확 유리수의 소수 3자리 반올림. 값마다 반올림 경계((k+½)/1000)까지 거리가
  RECORD_BOUNDARY_MARGIN_PX = 2·COORDS_ABS_PX 이하면 생성을 거부한다(검증 규칙). 폭 · 높이는 두 좌표의
  차라 구현 오차가 최대 2·COORDS_ABS_PX 까지 합쳐지므로, 이 여유가 있어야 좌표 허용오차 안의 구현이
  같은 소수 3자리(동점 짝수든 HALF_UP 이든)를 낸다.

재생성: `python -m training.geometry_golden --write`(파일이 있으면 거부 — 바꿀 때는 새 판본 파일을 쓴다).
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from training.hashing import sha256_bytes

GOLDEN_PATH = "configs/train/geometry_golden_v01.json"
SCHEMA = "nova508.model_io.geometry_golden/v0.1"
MODEL_IO_VERSION = "nova508.model_io/v0.1"
SCOPE = (
    "기하만 — EXIF 적용 프레임 크기 · letterbox 크기 · 패딩 · 좌표 순방향 · 역방향 · 자르기 · 유지 · 레코드 xywh. "
    "화소 보간 · 모델 출력 · 폰 · 양자화 검증이 아니다. "
    "기하 골든 통과를 변환 · 양자화 정확도 통과라고 부르지 않는다. "
    "합성 골든 통과를 실폰 동작이라고 부르지 않는다."
)
# 좌표 허용오차(px). 레코드 경계 여유는 여기서 유도한다.
COORDS_ABS_PX = Fraction(1, 10**6)
TOLERANCE = {
    "integers": "exact",
    "retain": "exact",
    "count": "exact",
    "coords_abs_px": float(COORDS_ABS_PX),
    "coords_rtol": 0,
    "r_binary64": "exact",
    "record_xywh": "exact",
}
RECORD_DECIMALS = 3
# 레코드 값의 반올림 경계까지 거리(px)가 이 값보다 커야 한다 — 폭 · 높이 = 두 좌표의 차라 오차 2배
RECORD_BOUNDARY_MARGIN_PX = 2 * COORDS_ABS_PX
MIN_RETAIN_EXTENT = Fraction(1, 1000)  # 유지 판정 폭 · 높이는 정확히 0 이거나 이 값 이상
SWAP_ORIENTATIONS = frozenset({5, 6, 7, 8})

ORIENTATION_STORED_WH = (5, 3)
ORIENTATION_POINT = (1, 0)

# (id, group, note, stored_wh, exif_orientation, input_wh, inverse input_xyxy, forward frame_xyxy)
# approved9 의 입력은 정합안 제안 JSON(sha256 0a5d99de…2a22) 과 같다. forward 상자 · supplement 는 미니스펙
# 구현 규약 §2-10(검증 규칙 승인).
CASES = [
    (
        "wide_axis_scale",
        "approved9",
        "가로 2.2:1, 축별 배율(sx ≠ sy) — 공통 r 로 역변환하면 y 가 어긋난다",
        (4032, 1816),
        1,
        (640, 640),
        [(100, 200, 160, 240)],
        [(630, 150, 1008, 405)],
    ),
    (
        "tall",
        "approved9",
        "세로 사진, 좌우 패딩",
        (1080, 1920),
        1,
        (640, 640),
        [(150, 500, 170, 560)],
        [(30, 1500, 90, 1680)],
    ),
    (
        "rectangular_input",
        "approved9",
        "직사각 입력 640×320",
        (4032, 1816),
        1,
        (640, 320),
        [(320, 100, 400, 150)],
        [(2016, 530, 2520, 845)],
    ),
    (
        "odd_padding",
        "approved9",
        "홀수 패딩 — 남는 1픽셀은 아래",
        (1280, 722),
        1,
        (640, 640),
        [(0, 139, 640, 500)],
        [(0, 0, 1280, 722)],
    ),
    (
        "half_even_down",
        "approved9",
        "2.5 → 2(동점 짝수)",
        (1280, 5),
        1,
        (640, 640),
        [(0, 319, 640, 321)],
        [(0, 0, 1280, 5)],
    ),
    (
        "half_even_up",
        "approved9",
        "3.5 → 4(동점 짝수)",
        (1280, 7),
        1,
        (640, 640),
        [(0, 318, 640, 322)],
        [(0, 0, 1280, 7)],
    ),
    (
        "minimum_dimension",
        "approved9",
        "0.15625 → max(1, 0) = 1",
        (4096, 1),
        1,
        (640, 640),
        [(0, 319, 640, 320)],
        [(0, 0, 4096, 1)],
    ),
    (
        "clip_and_discard",
        "approved9",
        "원본 밖 자르기 · 패딩 안 상자는 자른 뒤 높이 0 이라 버림",
        (4032, 1816),
        1,
        (640, 640),
        [(600, 170, 650, 190), (100, 10, 120, 30)],
        [(3780, 0, 4032, 88)],
    ),
    ("empty", "approved9", "상자 없음", (4032, 1816), 1, (640, 640), [], []),
    (
        "square",
        "supplement",
        "정사각 원본, 패딩 0",
        (3000, 3000),
        1,
        (640, 640),
        [(64, 128, 320, 400)],
        [(300, 600, 1500, 1875)],
    ),
    (
        "exif6_portrait",
        "supplement",
        "EXIF 6 — 적용 프레임은 가로 · 세로가 바뀐다",
        (4032, 3024),
        6,
        (640, 640),
        [(100, 200, 160, 240)],
        [(300, 1200, 600, 1600)],
    ),
    (
        "exif8_axis_scale",
        "supplement",
        "EXIF 8 — wide_axis_scale 의 전치",
        (4032, 1816),
        8,
        (640, 640),
        [(200, 100, 240, 160)],
        [(150, 630, 405, 1008)],
    ),
    (
        "exif3_no_swap",
        "supplement",
        "EXIF 3 — 180° 회전, 크기 그대로",
        (1080, 1920),
        3,
        (640, 640),
        [(150, 500, 170, 560)],
        [(30, 1500, 90, 1680)],
    ),
    (
        "binary64_tie",
        "supplement",
        "정확값 62.5 동점, binary64 곱 62.50000000000001 → 63(정본) · 정확 유리수는 62",
        (7424, 725),
        1,
        (640, 640),
        [(0, 289, 640, 351)],
        [(0, 0, 7424, 725)],
    ),
]


def fl(q: Fraction) -> float:
    """정확 유리수 → binary64(올바른 반올림, 동점 짝수)."""
    return float(q)


def frame_wh(stored_wh: tuple[int, int], orientation: int) -> tuple[int, int]:
    """EXIF 적용 프레임 크기. 5~8 은 가로 · 세로를 바꾸고, 그 밖(1~4 및 범위 밖 값)은 그대로다(현재 동작)."""
    ws, hs = stored_wh
    return (hs, ws) if orientation in SWAP_ORIENTATIONS else (ws, hs)


def orient_point(x: int, y: int, stored_wh: tuple[int, int], orientation: int) -> tuple[int, int]:
    """저장 프레임 화소 index → 적용 프레임 화소 index(model_io v0.1 §2)."""
    ws, hs = stored_wh
    table = {
        1: (x, y),
        2: (ws - 1 - x, y),
        3: (ws - 1 - x, hs - 1 - y),
        4: (x, hs - 1 - y),
        5: (y, x),
        6: (hs - 1 - y, x),
        7: (hs - 1 - y, ws - 1 - x),
        8: (y, ws - 1 - x),
    }
    return table.get(orientation, (x, y))


def letterbox_size(w: int, h: int, in_w: int, in_h: int) -> dict:
    """정본(binary64 연산 순서) 크기와 정확 유리수 크기."""
    r = min(fl(Fraction(in_w, w)), fl(Fraction(in_h, h)))
    new = [max(1, round(Fraction(fl(Fraction(n) * Fraction(r))))) for n in (w, h)]
    r_exact = min(Fraction(in_w, w), Fraction(in_h, h))
    exact = [max(1, round(n * r_exact)) for n in (w, h)]
    pad_x, pad_y = (in_w - new[0]) // 2, (in_h - new[1]) // 2
    return {
        "r_binary64": r,
        "new_wh": new,
        "pad_ltrb": [pad_x, pad_y, in_w - new[0] - pad_x, in_h - new[1] - pad_y],
        "scale_xy_rational": [str(Fraction(new[0], w)), str(Fraction(new[1], h))],
        "new_wh_exact_rational": exact,
        "binary64_differs_from_exact": new != exact,
    }


def _axes(lb: dict, frame: tuple[int, int]):
    (w, h), (nw, nh), (px, py) = frame, lb["new_wh"], lb["pad_ltrb"][:2]
    return zip([px, py, px, py], [w, h, w, h], [nw, nh, nw, nh], strict=True)


def forward(box, lb: dict, frame: tuple[int, int]) -> list[Fraction]:
    """원본 프레임 → letterbox 입력: x·new/n + pad(자르지 않음)."""
    return [
        Fraction(v) * n / size + pad
        for v, (pad, size, n) in zip(box, _axes(lb, frame), strict=True)
    ]


def inverse(box, lb: dict, frame: tuple[int, int]) -> list[Fraction]:
    """letterbox 입력 → 원본 프레임: (x − pad)·size/new, 그다음 [0, size] 로 자른다."""
    return [
        max(Fraction(0), min(Fraction(size), (Fraction(v) - pad) * size / n))
        for v, (pad, size, n) in zip(box, _axes(lb, frame), strict=True)
    ]


def boundary_distance_px(v: Fraction) -> Fraction:
    """v 에서 가장 가까운 소수 3자리 반올림 경계 (k+½)/1000 까지의 거리(px, 정확 유리수)."""
    t = v * 10**RECORD_DECIMALS
    frac = t - (t.numerator // t.denominator)
    return abs(frac - Fraction(1, 2)) / 10**RECORD_DECIMALS


def _check_record_value(case_id: str, v: Fraction) -> None:
    if boundary_distance_px(v) <= RECORD_BOUNDARY_MARGIN_PX:
        raise ValueError(
            f"{case_id}: 레코드 값 {v} 가 반올림 경계에서 {RECORD_BOUNDARY_MARGIN_PX} px 이내 — 입력 상자를 바꿔라"
        )


def _check_extent(case_id: str, lo: Fraction, hi: Fraction) -> None:
    d = hi - lo
    if d != 0 and abs(d) < MIN_RETAIN_EXTENT:
        raise ValueError(f"{case_id}: 유지 판정 폭 {d} 가 0 에 너무 가깝다")


def build_case(
    case_id, group, note, stored_wh, orientation, input_wh, model_boxes, frame_boxes
) -> dict:
    fr = frame_wh(stored_wh, orientation)
    w, h = fr
    lb = letterbox_size(w, h, *input_wh)
    for b in frame_boxes:
        if not (0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h):
            raise ValueError(f"{case_id}: 순방향 상자 {b} 가 프레임 {fr} 밖이다")
    fwd = [forward(b, lb, fr) for b in frame_boxes]
    inv = [inverse(b, lb, fr) for b in model_boxes]
    retain, record = [], []
    for c in inv:
        _check_extent(case_id, c[0], c[2])
        _check_extent(case_id, c[1], c[3])
        keep = c[2] > c[0] and c[3] > c[1]
        retain.append(keep)
        if keep:
            xywh = [c[0], c[1], c[2] - c[0], c[3] - c[1]]
            for v in xywh:
                _check_record_value(case_id, v)
            record.append([fl(round(v, RECORD_DECIMALS)) for v in xywh])
    return {
        "id": case_id,
        "group": group,
        "note": note,
        "stored_wh": list(stored_wh),
        "exif_orientation": orientation,
        "frame_wh": list(fr),
        "input_wh": list(input_wh),
        "letterbox": lb,
        "forward": {
            "frame_xyxy": [list(b) for b in frame_boxes],
            "expected_input_xyxy": [[fl(v) for v in b] for b in fwd],
            "expected_input_xyxy_rational": [[str(v) for v in b] for b in fwd],
        },
        "inverse": {
            "input_xyxy": [list(b) for b in model_boxes],
            "expected_frame_xyxy": [[fl(v) for v in b] for b in inv],
            "expected_frame_xyxy_rational": [[str(v) for v in b] for b in inv],
            "retain": retain,
            "expected_record_xywh": record,
        },
    }


def build_orientation_map() -> dict:
    return {
        "stored_wh": list(ORIENTATION_STORED_WH),
        "point_xy": list(ORIENTATION_POINT),
        "orientations": [
            {
                "exif_orientation": o,
                "frame_wh": list(frame_wh(ORIENTATION_STORED_WH, o)),
                "point_xy": list(orient_point(*ORIENTATION_POINT, ORIENTATION_STORED_WH, o)),
            }
            for o in range(1, 9)
        ],
    }


def build() -> dict:
    ids = [c[0] for c in CASES]
    if len(set(ids)) != len(ids):
        raise ValueError("사례 id 중복")
    return {
        "schema": SCHEMA,
        "model_io_version": MODEL_IO_VERSION,
        "synthetic": True,
        "scope": SCOPE,
        "generator": "training.geometry_golden",
        "tolerance": dict(TOLERANCE),
        "orientation_map": build_orientation_map(),
        "cases": [build_case(*c) for c in CASES],
    }


def golden_bytes(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    data = golden_bytes(build())
    if args.write:
        with open(Path(GOLDEN_PATH), "xb") as f:
            f.write(data)
    print(sha256_bytes(data))


if __name__ == "__main__":
    main()

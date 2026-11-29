"""model_io v0.1 · 기하 골든 v0.1 시험(미니스펙 구현 규약 §4 T1~T13, 검증 규칙 · 4).

골든 기대값은 training.geometry_golden 의 독립 오라클이 만들었다. 여기서는 그 파일을 현재 구현
(training.preprocess · training.postprocess · training.data.decode_rgb)과 대조하고, 일부러 틀린 변형을
넣었을 때 골든이 잡는지(T13) 확인한다. 기하 통과는 변환 · 양자화 정확도 통과도, 실폰 동작도 아니다.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from training import geometry_golden as gg
from training.config import load_config
from training.data import decode_rgb
from training.postprocess import ModelIdent, PostCfg, detection_record, to_original_boxes
from training.preprocess import Letterbox, boxes_to_input, letterbox_params

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / "configs/train/model_io_v01.yaml"
DOC_PATH = ROOT / "configs/train/model_io_v01.md"
GOLDEN_FILE = ROOT / gg.GOLDEN_PATH
SPEC = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
GOLDEN = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
CASES = {c["id"]: c for c in GOLDEN["cases"]}
ATOL = GOLDEN["tolerance"]["coords_abs_px"]
EXIF_ORIENTATION = 0x0112

# 정합안 제안 JSON(sha256 0a5d99de…2a22, 미추적) 의 사례 이름. 파일 자체에는 기대지 않는다(게이트 조건 5).
APPROVED9 = [
    "wide_axis_scale",
    "tall",
    "rectangular_input",
    "odd_padding",
    "half_even_down",
    "half_even_up",
    "minimum_dimension",
    "clip_and_discard",
    "empty",
]
SUPPLEMENT = ["square", "exif6_portrait", "exif8_axis_scale", "exif3_no_swap", "binary64_tie"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _boxes(rows) -> np.ndarray:
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4)


# ---------------------------------------------------------------- 골든 검사기(구현 함수를 인자로 받는다)

REAL = {
    "letterbox": letterbox_params,  # (w, h, W, H) → Letterbox
    "to_input": boxes_to_input,  # (boxes, lb) → ndarray
    "to_original": to_original_boxes,  # (boxes, lb) → (orig, keep)
    "decode": decode_rgb,  # (path, w, h) → RGB ndarray
}


def _write_png(path: Path, arr: np.ndarray, orientation: int) -> None:
    im = Image.fromarray(arr)
    exif = im.getexif()
    exif[EXIF_ORIENTATION] = orientation
    im.save(path, format="PNG", exif=exif.tobytes())


@pytest.fixture(scope="module")
def frame_files(tmp_path_factory) -> dict:
    """방향표 표지 화소 PNG(o=1..8)와 EXIF 사례의 저장 크기 단색 PNG. 모듈에서 한 번만 쓴다."""
    d = tmp_path_factory.mktemp("frames")
    om = GOLDEN["orientation_map"]
    ws, hs = om["stored_wh"]
    xs, ys = om["point_xy"]
    marker = np.zeros((hs, ws, 3), dtype=np.uint8)
    marker[ys, xs] = 255
    files = {"orientation": {}, "cases": {}}
    for entry in om["orientations"]:
        p = d / f"o{entry['exif_orientation']}.png"
        _write_png(p, marker, entry["exif_orientation"])
        files["orientation"][entry["exif_orientation"]] = p
    for c in GOLDEN["cases"]:
        if c["exif_orientation"] != 1:
            ws_c, hs_c = c["stored_wh"]
            p = d / f"{c['id']}.png"
            _write_png(p, np.full((hs_c, ws_c, 3), 7, dtype=np.uint8), c["exif_orientation"])
            files["cases"][c["id"]] = p
    return files


def geometry_failures(impl: dict) -> list[str]:
    out = []
    for c in GOLDEN["cases"]:
        try:
            with np.errstate(all="ignore"):
                out += _case_failures(impl, c)
        # 변형 구현의 예외도 실패 한 줄로 남긴다
        except (ArithmeticError, ValueError, IndexError) as e:
            out.append(f"{c['id']}: 예외 {type(e).__name__}: {e}")
    return out


def _case_failures(impl: dict, c: dict) -> list[str]:
    out = []
    cid, exp_lb = c["id"], c["letterbox"]
    (w, h), (W, H) = c["frame_wh"], c["input_wh"]
    lb = impl["letterbox"](w, h, W, H)
    new = [lb.new_w, lb.new_h]
    pad = [lb.pad_x, lb.pad_y, W - lb.new_w - lb.pad_x, H - lb.new_h - lb.pad_y]
    if new != exp_lb["new_wh"]:
        out.append(f"{cid}: new_wh {new} ≠ 기대 {exp_lb['new_wh']}")
    if pad != exp_lb["pad_ltrb"]:
        out.append(f"{cid}: pad_ltrb {pad} ≠ 기대 {exp_lb['pad_ltrb']}")
    if lb.r != exp_lb["r_binary64"]:
        out.append(f"{cid}: r {lb.r!r} ≠ 기대 {exp_lb['r_binary64']!r}")
    inv = c["inverse"]
    orig, keep = impl["to_original"](_boxes(inv["input_xyxy"]), lb)
    exp = _boxes(inv["expected_frame_xyxy"])
    if orig.shape != exp.shape:
        out.append(f"{cid}: 역변환 개수 {orig.shape[0]} ≠ 기대 {exp.shape[0]}")
    elif exp.size and not (err := float(np.abs(orig - exp).max())) <= ATOL:
        out.append(f"{cid}: 역변환 max_abs {err:.6g} px > {ATOL}")
    if [bool(k) for k in keep] != inv["retain"]:
        out.append(f"{cid}: retain {[bool(k) for k in keep]} ≠ 기대 {inv['retain']}")
    fwd = c["forward"]
    got = impl["to_input"](_boxes(fwd["frame_xyxy"]), lb)
    exp = _boxes(fwd["expected_input_xyxy"])
    if got.shape != exp.shape:
        out.append(f"{cid}: 순방향 개수 {got.shape[0]} ≠ 기대 {exp.shape[0]}")
    elif exp.size and not (err := float(np.abs(got - exp).max())) <= ATOL:
        out.append(f"{cid}: 순방향 max_abs {err:.6g} px > {ATOL}")
    return out


def frame_failures(decode, files: dict) -> list[str]:
    out = []
    for entry in GOLDEN["orientation_map"]["orientations"]:
        o, (fw, fh) = entry["exif_orientation"], entry["frame_wh"]
        try:
            arr = decode(files["orientation"][o], fw, fh)
        except ValueError as e:
            out.append(f"orientation_map o={o}: 해독 거부 {e}")
            continue
        if arr.shape[1::-1] != (fw, fh):
            out.append(
                f"orientation_map o={o}: frame_wh {list(arr.shape[1::-1])} ≠ 기대 {[fw, fh]}"
            )
            continue
        ya, xa = (int(v) for v in np.argwhere(arr[..., 0] == 255)[0])
        if [xa, ya] != entry["point_xy"]:
            out.append(f"orientation_map o={o}: 표지 {[xa, ya]} ≠ 기대 {entry['point_xy']}")
    for cid, path in files["cases"].items():
        fw, fh = CASES[cid]["frame_wh"]
        try:
            arr = decode(path, fw, fh)
        except ValueError as e:
            out.append(f"{cid}: 해독 거부 {e}")
            continue
        if arr.shape[1::-1] != (fw, fh):
            out.append(f"{cid}: frame_wh {list(arr.shape[1::-1])} ≠ 기대 {[fw, fh]}")
    return out


# ---------------------------------------------------------------- T1 · T2 · 조건 4


def test_t1_golden_reproducible_and_hash_recorded():
    data = GOLDEN_FILE.read_bytes()
    assert data == gg.golden_bytes(gg.build())
    sha = hashlib.sha256(data).hexdigest()
    assert SPEC["golden_geometry"]["path"] == gg.GOLDEN_PATH
    assert SPEC["golden_geometry"]["sha256"] == sha
    assert sha in DOC_PATH.read_text(encoding="utf-8")


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names |= {f"{node.module}.{a.name}" for a in node.names}
    return names


def test_t2_oracle_is_independent_of_implementation():
    names = _imports(ROOT / "training/geometry_golden.py")
    forbidden = {"training.preprocess", "training.postprocess", "cv2", "numpy", "torch"}
    bad = {n for n in names if n in forbidden or n.split(".")[0] in {"cv2", "numpy", "torch"}}
    assert not bad, bad


def test_existing_modules_do_not_import_oracle():
    """게이트 조건 4: training/ · fl/ 의 다른 모듈은 geometry_golden 을 import 하지 않는다."""
    offenders = []
    for path in sorted([*(ROOT / "training").rglob("*.py"), *(ROOT / "fl").rglob("*.py")]):
        if path.name == "geometry_golden.py":
            continue
        if any("geometry_golden" in n for n in _imports(path)):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, offenders


# ---------------------------------------------------------------- T3 · T4 · T5 · T9(실제 구현)


def test_t3_t4_t5_implementation_matches_golden():
    assert geometry_failures(REAL) == []


def test_t3_max_abs_error_is_tiny():
    """보고용: 오라클 대 구현 좌표 최대 절대차(순방향 · 역방향)."""
    worst = 0.0
    for c in GOLDEN["cases"]:
        lb = letterbox_params(*c["frame_wh"], *c["input_wh"])
        orig, _ = to_original_boxes(_boxes(c["inverse"]["input_xyxy"]), lb)
        fwd = boxes_to_input(_boxes(c["forward"]["frame_xyxy"]), lb)
        for got, exp in (
            (orig, c["inverse"]["expected_frame_xyxy"]),
            (fwd, c["forward"]["expected_input_xyxy"]),
        ):
            if len(exp):
                worst = max(worst, float(np.abs(got - _boxes(exp)).max()))
    assert worst <= 1e-9  # 허용오차 1e-6 보다 훨씬 작다(binary64 수 ULP)


def test_t3_binary64_rule_equals_code_beyond_golden():
    """정본(binary64) 크기 규칙 = 현재 코드. 동점 입력 30건(한 변 7424) + 결정적 무작위 크기."""
    rng = np.random.default_rng(1115)
    sizes = [(w, 7424) for w in (725, 1305, 1421, 2581, 2697, 2813, 2929, 5017)]
    sizes += [(7424, h) for h in (725, 5829)]
    sizes += [tuple(int(v) for v in rng.integers(1, 8193, 2)) for _ in range(3000)]
    for W, H in [(640, 640), (640, 320), (960, 960)]:
        for w, h in sizes:
            lb = letterbox_params(w, h, W, H)
            ref = gg.letterbox_size(w, h, W, H)
            assert [lb.new_w, lb.new_h] == ref["new_wh"], (w, h, W, H)
            assert [lb.pad_x, lb.pad_y] == ref["pad_ltrb"][:2], (w, h, W, H)
            assert lb.r == ref["r_binary64"], (w, h, W, H)
    tie = gg.letterbox_size(7424, 725, 640, 640)
    assert tie["new_wh"] == [640, 63] and tie["new_wh_exact_rational"] == [640, 62]


def test_t9_exif_frames_match_golden(frame_files):
    assert frame_failures(decode_rgb, frame_files) == []


# ---------------------------------------------------------------- T6 레코드


def test_t6_detection_record_bbox_matches_golden():
    post = PostCfg("deploy", 0.25, 0.7, 300)
    ident = ModelIdent(
        "yolo11n", "golden:v0.1", hashlib.sha256(b"nova508 geometry golden v0.1").hexdigest()
    )
    for c in GOLDEN["cases"]:
        inv = c["inverse"]
        n = len(inv["input_xyxy"])
        lb = letterbox_params(*c["frame_wh"], *c["input_wh"])
        rec = detection_record(
            _boxes(inv["input_xyxy"]),
            # 입력 순서 = 점수 내림차순
            np.array([0.9 - 0.1 * i for i in range(n)], dtype=np.float64),
            np.zeros(n, dtype=np.int64),
            lb,
            ident=ident,
            det_aihub_ids=(302,),
            class_map_version="e01-scratch-nc1-v1",
            post=post,
        )
        assert [d["bbox_xywh"] for d in rec["detections"]] == inv["expected_record_xywh"], c["id"]
        assert [d["aihub_id"] for d in rec["detections"]] == [302] * sum(inv["retain"])


# ---------------------------------------------------------------- T7 · T8 골든 내부 정합


def test_t7_golden_structure_and_internal_consistency():
    assert GOLDEN["schema"] == "nova508.model_io.geometry_golden/v0.1"
    assert GOLDEN["model_io_version"] == "nova508.model_io/v0.1" and GOLDEN["synthetic"] is True
    assert "기하 골든 통과를 변환 · 양자화 정확도 통과라고 부르지 않는다." in GOLDEN["scope"]
    assert "합성 골든 통과를 실폰 동작이라고 부르지 않는다." in GOLDEN["scope"]
    assert [c["id"] for c in GOLDEN["cases"] if c["group"] == "approved9"] == APPROVED9
    assert [c["id"] for c in GOLDEN["cases"] if c["group"] == "supplement"] == SUPPLEMENT
    assert SPEC["golden_geometry"]["cases"] == {"approved9": 9, "supplement": 5}
    assert (
        len(GOLDEN["orientation_map"]["orientations"])
        == SPEC["golden_geometry"]["orientation_map"]
        == 8
    )
    for c in GOLDEN["cases"]:
        cid, lb = c["id"], c["letterbox"]
        ws, hs = c["stored_wh"]
        swap = c["exif_orientation"] in SPEC["frame"]["swap_orientations"]
        assert c["frame_wh"] == ([hs, ws] if swap else [ws, hs]), cid
        (w, h), (W, H), (nw, nh) = c["frame_wh"], c["input_wh"], lb["new_wh"]
        assert lb["scale_xy_rational"] == [str(Fraction(nw, w)), str(Fraction(nh, h))], cid
        assert (
            lb["pad_ltrb"][0] + lb["pad_ltrb"][2] == W - nw
            and lb["pad_ltrb"][1] + lb["pad_ltrb"][3] == H - nh
        )
        assert lb["pad_ltrb"][0] == (W - nw) // 2 and lb["pad_ltrb"][1] == (H - nh) // 2, cid
        assert lb["binary64_differs_from_exact"] == (lb["new_wh"] != lb["new_wh_exact_rational"]), (
            cid
        )
        assert lb["binary64_differs_from_exact"] == (cid == "binary64_tie")
        for block, f, r in (
            ("forward", "expected_input_xyxy", "expected_input_xyxy_rational"),
            ("inverse", "expected_frame_xyxy", "expected_frame_xyxy_rational"),
        ):
            for fb, rb in zip(c[block][f], c[block][r], strict=True):
                assert fb == [float(Fraction(s)) for s in rb], cid
        inv = c["inverse"]
        assert len(inv["expected_frame_xyxy"]) == len(inv["input_xyxy"]) == len(inv["retain"])
        assert len(inv["expected_record_xywh"]) == sum(inv["retain"])
        for rb, keep in zip(inv["expected_frame_xyxy_rational"], inv["retain"], strict=True):
            q = [Fraction(s) for s in rb]
            assert keep == (q[2] > q[0] and q[3] > q[1]), cid
            assert all(0 <= v <= lim for v, lim in zip(q, [w, h, w, h], strict=True)), cid


def _boundary_distance_px(v: Fraction) -> Fraction:
    """가장 가까운 소수 3자리 반올림 경계 (k+½)/1000 까지 거리(px) — 오라클 함수와 따로 계산한다."""
    t = v * 1000
    return abs(t - math.floor(t) - Fraction(1, 2)) / 1000


def test_t8_record_values_clear_boundary_by_twice_coord_tolerance():
    """검증 규칙: 폭 · 높이 = 두 좌표의 차라 구현 오차가 2·coords_abs_px 까지 합쳐진다. 모든 레코드 값은
    반올림 경계에서 그보다 멀어야 좌표 허용오차 안의 구현이 같은 소수 3자리를 낸다."""
    margin = 2 * Fraction(1, 10**6)
    assert (
        float(margin / 2)
        == GOLDEN["tolerance"]["coords_abs_px"]
        == SPEC["transform"]["tolerance"]["coords_abs_px"]
    )
    assert gg.COORDS_ABS_PX == margin / 2 and gg.RECORD_BOUNDARY_MARGIN_PX == margin
    assert SPEC["golden_geometry"]["record_boundary_margin_px"] == float(margin)
    distances = []
    for c in GOLDEN["cases"]:
        inv = c["inverse"]
        kept = [
            rb
            for rb, k in zip(inv["expected_frame_xyxy_rational"], inv["retain"], strict=True)
            if k
        ]
        for rb, rec in zip(kept, inv["expected_record_xywh"], strict=True):
            x1, y1, x2, y2 = (Fraction(s) for s in rb)
            for v, r in zip((x1, y1, x2 - x1, y2 - y1), rec, strict=True):
                d = _boundary_distance_px(v)
                assert d > margin, (c["id"], v, d)
                assert d == gg.boundary_distance_px(v)
                assert r == float(round(v, 3)), (c["id"], v)
                distances.append(d)
    # 문서 §9 · yaml 에 적은 현재 최소 거리
    assert min(distances) == Fraction(SPEC["golden_geometry"]["record_boundary_min_distance_px"])
    assert min(distances) == Fraction(1, 6000)


def _identity_case(box) -> dict:
    """640×640 원본 → 640×640 입력(r = 1, 패딩 0): 역변환이 항등이라 상자 값이 그대로 레코드 값이 된다."""
    return gg.build_case("probe", "supplement", "경계 시험", (640, 640), 1, (640, 640), [box], [])


@pytest.mark.parametrize(
    "box",
    [
        (10.00050001, 20, 30, 40),  # 경계 10.0005 에서 약 1e-8 px(검증 규칙 예)
        (Fraction(10000502, 10**6), 20, 30, 40),  # 정확히 2e-6 px — 이하이므로 거부(옛 규칙은 통과)
        (10, 20, Fraction(30000501, 10**6), 40),  # x2 쪽: 폭 20.000501 이 경계에서 1e-6 px
    ],
)
def test_t8_generator_rejects_values_within_margin(box):
    with pytest.raises(ValueError, match="반올림 경계"):
        _identity_case(box)


def test_t8_generator_accepts_values_beyond_margin():
    c = _identity_case((Fraction(10000503, 10**6), 20, 30, 40))  # x1 · 폭 모두 경계에서 3e-6 px
    assert c["inverse"]["retain"] == [True]
    assert c["inverse"]["expected_record_xywh"] == [[10.001, 20.0, 19.999, 20.0]]


def test_golden_has_at_most_one_retained_box_per_case():
    """다중 검출 정렬 · 점수 동점 · NMS 는 이 골든의 검증 범위가 아니다(문서 §9)."""
    assert max(sum(c["inverse"]["retain"]) for c in GOLDEN["cases"]) == 1
    assert SPEC["golden_geometry"]["max_retained_per_case"] == 1
    assert "다중 검출 정렬 · 점수 동점 · NMS" in DOC_PATH.read_text(encoding="utf-8")


# ---------------------------------------------------------------- T10 · T11 · T12


def test_t10_profiles_follow_configs():
    for name, prof in SPEC["profiles"].items():
        cfg = load_config([ROOT / p for p in prof["configs"]])
        e = cfg.eval
        assert prof["postprocess"] == {
            "eval": {"conf": e.conf_eval, "iou": e.nms_iou, "max_det": e.max_det_eval},
            "deploy": {"conf": e.conf_deploy, "iou": e.nms_iou, "max_det": e.max_det_deploy},
        }, name
    e01 = SPEC["profiles"]["e01-scratch-nc1"]
    cfg = load_config([ROOT / p for p in e01["configs"]])
    assert cfg.model.arch == e01["arch"] and cfg.model.nc == e01["nc"] == 1
    assert (
        list(cfg.model.imgsz) == e01["input_wh"]
        and list(cfg.data.det_classes) == e01["det_classes"]
    )
    W, H = e01["input_wh"]
    anchors = sum((W // s) * (H // s) for s in (8, 16, 32))
    assert e01["raw_output_shape"] == [1, 4 + cfg.model.nc, anchors] == [1, 5, 8400]
    assert e01["postprocess"]["deploy"]["max_det"] == 300
    # R4: 300 은 E01 profile 에만 — base(합성 smoke · v0) deploy 는 100 그대로
    assert SPEC["profiles"]["base"]["postprocess"]["deploy"]["max_det"] == 100
    assert load_config([ROOT / "configs/train/base.yaml"]).eval.max_det_deploy == 100
    cm = SPEC["class_map"]
    assert cm["name"] == e01["class_map"] == "e01-scratch-nc1-v1"
    assert cm["nc"] == 1 and cm["rows"] == [{"class_index": 0, "category_id": 302}]


def test_t11_v0_files_unchanged():
    pins = SPEC["v0_files_unchanged"]
    assert pins == {
        "configs/train/model_io_v0.yaml": "074f821b27b55cd03682b1aca97d5784d5a686462052913b5fbfa8d08cef2e5c",
        "configs/train/golden_detections_v0.json": "a69b460a8951bc3ee9932c762a2e01b6396c2846ad87753ad587384d4abe9bcf",
    }
    for rel, sha in pins.items():
        assert _sha(ROOT / rel) == sha, rel


def _check_ref(path: Path, ref: dict) -> None:
    a, b = ref["lines"]
    lines = path.read_text(encoding="utf-8").splitlines()
    block = "\n".join(lines[a - 1 : b])
    for s in ref["must_contain"]:
        assert s in block, f"{ref['id']}: {path.name}:{a}-{b} 에 {s!r} 없음"


def test_t12_code_refs_point_at_formulas():
    refs = SPEC["code_refs"]
    assert len({r["id"] for r in refs}) == len(refs)
    doc = DOC_PATH.read_text(encoding="utf-8")
    for ref in refs:
        _check_ref(ROOT / ref["file"], ref)
        a, b = ref["lines"]
        cite = f"{ref['file']}:{a}" if a == b else f"{ref['file']}:{a}-{b}"
        assert cite in doc, f"문서에 {cite} 인용 없음"


def test_t12_library_refs_and_versions():
    for ref in SPEC["library_refs"]:
        assert importlib.metadata.version(ref["dist"]) == ref["version"], ref["id"]
        base = Path(importlib.util.find_spec(ref["package"]).submodule_search_locations[0])
        _check_ref(base / ref["file"], ref)


def test_doc_states_status_and_claim_limits():
    doc = DOC_PATH.read_text(encoding="utf-8")
    assert SPEC["status"] == "draft" and "상태: `draft`" in doc
    assert "기하 골든 통과를 변환 · 양자화 정확도 통과라고 부르지 않는다." in doc
    assert "합성 골든 통과를 실폰 동작이라고 부르지 않는다." in doc
    assert "r = min(fl(W/w), fl(H/h))" in doc and "7424×725" in doc
    assert "레코드 반올림 방식" in doc  # 골든이 잡지 못하는 것


# ---------------------------------------------------------------- T13 변이 감지


def _lb(w, h, W, H, r, nw, nh, px, py) -> Letterbox:
    return Letterbox(w, h, W, H, r, nw, nh, px, py)


def _lb_half_up(w, h, W, H):  # (a) 동점 올림
    r = min(W / w, H / h)
    nw, nh = max(1, math.floor(w * r + 0.5)), max(1, math.floor(h * r + 0.5))
    return _lb(w, h, W, H, r, nw, nh, (W - nw) // 2, (H - nh) // 2)


def _lb_no_min1(w, h, W, H):  # (b) max(1, ·) 제거
    r = min(W / w, H / h)
    nw, nh = round(w * r), round(h * r)
    return _lb(w, h, W, H, r, nw, nh, (W - nw) // 2, (H - nh) // 2)


def _to_original_common_r(boxes, lb):  # (c) 공통 r 로 역변환
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip((b[:, [0, 2]] - lb.pad_x) / lb.r, 0, lb.w)
    b[:, [1, 3]] = np.clip((b[:, [1, 3]] - lb.pad_y) / lb.r, 0, lb.h)
    return b, (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])


def _lb_pad_ceil(w, h, W, H):  # (d) 패딩 올림
    lb = letterbox_params(w, h, W, H)
    return _lb(w, h, W, H, lb.r, lb.new_w, lb.new_h, -((lb.new_w - W) // 2), -((lb.new_h - H) // 2))


def _to_original_keep_before_clip(boxes, lb):  # (e) 자르기 전에 유지 판정
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - lb.pad_x) / lb.sx
    b[:, [1, 3]] = (b[:, [1, 3]] - lb.pad_y) / lb.sy
    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, lb.w)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, lb.h)
    return b, keep


_SWAPPED_6_8 = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,  # 바른 값은 ROTATE_270
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,  # 바른 값은 ROTATE_90
}


def _decode_swap_6_8(path, w, h):  # (f) EXIF 6 · 8 뒤바꿈
    with Image.open(path) as im:
        method = _SWAPPED_6_8.get(im.getexif().get(EXIF_ORIENTATION, 1))
        return np.asarray((im.transpose(method) if method is not None else im).convert("RGB"))


def _decode_ignore_exif(path, w, h):  # (g) EXIF 무시
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _lb_exact_rational(w, h, W, H):  # (h) 정확 유리수 크기
    r = min(Fraction(W, w), Fraction(H, h))
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    return _lb(w, h, W, H, float(r), nw, nh, (W - nw) // 2, (H - nh) // 2)


MUTATIONS = {
    "a_half_up": ({"letterbox": _lb_half_up}, "half_even_down"),
    "b_no_min1": ({"letterbox": _lb_no_min1}, "minimum_dimension"),
    "c_common_r_inverse": ({"to_original": _to_original_common_r}, "wide_axis_scale"),
    "d_pad_ceil": ({"letterbox": _lb_pad_ceil}, "odd_padding"),
    "e_keep_before_clip": ({"to_original": _to_original_keep_before_clip}, "clip_and_discard"),
    "f_swap_exif_6_8": ({"decode": _decode_swap_6_8}, "orientation_map o=6"),
    "g_ignore_exif": ({"decode": _decode_ignore_exif}, "exif6_portrait"),
    "h_exact_rational_size": ({"letterbox": _lb_exact_rational}, "binary64_tie"),
}

# 변형마다 실패해야 하는 사례 전체(이보다 많거나 적으면 변형 · 검사기 쪽 오류). 근거:
# c — sx ≠ sy 이고 상자가 자르기에 묻히지 않는 사례만. d — new 와 입력의 차가 홀수인 사례만.
# g — 크기가 바뀌는 EXIF 사례와 o=2..8 표지(exif3 은 크기가 같아 표지 o=3 이 잡는다).
MUTATION_CASES = {
    "a_half_up": {"half_even_down"},
    "b_no_min1": {"minimum_dimension"},
    "c_common_r_inverse": {
        "wide_axis_scale",
        "rectangular_input",
        "clip_and_discard",
        "exif8_axis_scale",
        "half_even_down",
        "binary64_tie",
    },
    "d_pad_ceil": {"odd_padding", "minimum_dimension", "binary64_tie"},
    "e_keep_before_clip": {"clip_and_discard"},
    "f_swap_exif_6_8": {"orientation_map o=6", "orientation_map o=8"},
    "g_ignore_exif": {"exif6_portrait", "exif8_axis_scale"}
    | {f"orientation_map o={o}" for o in range(2, 9)},
    "h_exact_rational_size": {"binary64_tie"},
}


def mutation_failures(name: str, files: dict) -> list[str]:
    patch, _ = MUTATIONS[name]
    impl = {**REAL, **patch}
    out = geometry_failures(impl)
    if "decode" in patch:
        out += frame_failures(impl["decode"], files)
    return out


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_t13_golden_catches_mutation(name, frame_files):
    failures = mutation_failures(name, frame_files)
    expected = MUTATIONS[name][1]
    assert any(f.startswith(f"{expected}:") for f in failures), (name, failures)
    assert {f.split(":")[0] for f in failures} == MUTATION_CASES[name], (name, failures)

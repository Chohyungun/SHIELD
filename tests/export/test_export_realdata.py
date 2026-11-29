"""1102a: 실데이터 경로(fail-closed) · 프레임 규약(D19 — EXIF 적용 프레임, 검증 규칙) · 체크포인트 적재 · train 보정.

실데이터는 쓰지 않는다 — 모든 이미지는 tmp_path 에 만든 합성 JPEG 이다. 골든 프레임 시험만 로컬 설정
(configs/local/realdata.yaml 의 golden) 이 있을 때 A 가 지정한 이미지 1장으로 돈다.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from export import calib, checkpoint, nms, realdata

EXIF_ORIENTATION = 0x0112


def _jpeg(path, w, h, orientation=None, seed=0):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    exif = Image.Exif()
    if orientation is not None:
        exif[EXIF_ORIENTATION] = orientation
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=95, exif=exif)
    return path


def _approval(tmp_path, root):
    cfg = tmp_path / "realdata.yaml"
    cfg.write_text(yaml.safe_dump({"approval": "test", "approved_roots": [str(root)]}), encoding="utf-8")
    return realdata.load_approval(cfg)


# --- 프레임 규약 ---------------------------------------------------------------------------

@pytest.mark.parametrize("orientation,shape", [(None, (20, 40, 3)), (1, (20, 40, 3)), (3, (20, 40, 3)),
                                               (6, (40, 20, 3)), (8, (40, 20, 3)),
                                               (0, (20, 40, 3)), (9, (20, 40, 3))])
def test_read_label_frame_applies_exif_orientation_once(tmp_path, orientation, shape):
    # D19: 라벨 프레임 = EXIF 적용 프레임. 5~8 은 가로 · 세로가 바뀌고, 1~8 밖은 항등(model_io v0.1 §2).
    p = _jpeg(tmp_path / "a.jpg", 40, 20, orientation)
    rgb, orient = realdata.read_label_frame(p)
    assert rgb.shape == shape and rgb.dtype == np.uint8
    assert orient == orientation


def test_letterbox_nchw_follows_app_rule(tmp_path):
    rgb = np.full((30, 40, 3), 200, np.uint8)  # 4:3 → 64×64 에서 위아래 패딩
    x, lb = realdata.letterbox_nchw(rgb, 64, 64)
    assert lb == nms.letterbox_params(40, 30, 64, 64)
    assert x.shape == (1, 3, 64, 64) and x.dtype == np.float32
    assert np.allclose(x[0, :, : lb.top], 114 / 255)
    assert np.allclose(x[0, :, lb.top + 5: lb.top + lb.new_h - 5], 200 / 255)


def test_label_frame_coords_roundtrip_with_rotated_tag(tmp_path):
    # 회전 태그(6)가 있으면 라벨 프레임은 1816×4032: 라벨 프레임 상자 → 모델 입력 좌표 → postprocess → 같은 상자.
    p = _jpeg(tmp_path / "rot6.jpg", 4032, 1816, orientation=6)
    rgb, _ = realdata.read_label_frame(p)
    assert (rgb.shape[1], rgb.shape[0]) == (1816, 4032)
    box = [1000.0, 500.0, 200.0, 140.0]
    got = realdata.roundtrip_box(box, rgb.shape[1], rgb.shape[0], 640, 640)
    assert got == pytest.approx(box, abs=1e-6)


def test_cv2_imread_and_label_frame_agree_on_exif_rotation(tmp_path):
    # OpenCV(cv2.imread · imdecode, ultralytics patches.imread 포함) 는 Orientation 6 을 회전해 읽는다(02_C_report
    # §13-3). D19 이후 export 도 EXIF 를 적용하므로 같은 크기를 읽는다. IGNORE_ORIENTATION 만 저장 프레임이다.
    import cv2

    p = _jpeg(tmp_path / "o6.jpg", 40, 20, orientation=6)
    assert cv2.imread(str(p)).shape[:2] == (40, 20)
    assert cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION).shape[:2] == (20, 40)
    assert realdata.read_label_frame(p)[0].shape[:2] == (40, 20)


def test_golden_frame_coords(tmp_path):
    # D19 이후 golden 의 width · height · boxes_xywh 는 EXIF 적용 프레임 값으로 읽는다(A 확인 전 — 구현 규약 보고 미확인).
    golden = realdata.golden_spec()  # A 지정 전이면 None
    if golden is None:
        pytest.skip("데이터 모듈 골든 프레임 미지정(configs/local/realdata.yaml golden)")
    assert realdata.sha256_file(golden["path"]) == golden["sha256"]
    rgb, orient = realdata.read_label_frame(golden["path"])
    assert (rgb.shape[1], rgb.shape[0]) == (golden["width"], golden["height"])
    assert orient in {5, 6, 7, 8}  # A 는 회전 표지가 있는 이미지를 고른다(검증 규칙 3)
    for box in golden["boxes_xywh"]:
        assert realdata.roundtrip_box(box, golden["width"], golden["height"], 640, 640) == \
            pytest.approx(box, abs=1e-6)


# --- fail-closed 경로 -----------------------------------------------------------------------

def test_missing_approval_file_rejected(tmp_path):
    with pytest.raises(realdata.RealDataNotApproved):
        realdata.load_approval(tmp_path / "nope.yaml")


def test_path_outside_approved_root_rejected(tmp_path):
    root = tmp_path / "ok"
    root.mkdir()
    appr = _approval(tmp_path, root)
    assert realdata.require_approved(root / "train" / "images", appr) == (root / "train" / "images").resolve()
    for bad in (tmp_path / "other", root / ".." / "other"):
        with pytest.raises(realdata.RealDataNotApproved):
            realdata.require_approved(bad, appr)


# --- train 보정 -----------------------------------------------------------------------------

def test_calibration_from_train_dir_is_deterministic(tmp_path):
    root = tmp_path / "yolo"
    for i in range(6):
        _jpeg(root / "train" / "images" / f"t{i}.jpg", 48, 32, seed=i)
    appr = _approval(tmp_path, root)
    a = calib.from_image_dir(root / "train" / "images", n=4, seed=0, hw=(32, 32), approval=appr)
    b = calib.from_image_dir(root / "train" / "images", n=4, seed=0, hw=(32, 32), approval=appr)
    assert a.data.shape == (4, 3, 32, 32)
    assert a.descriptor == b.descriptor
    assert a.descriptor["split"] == "train" and a.descriptor["n"] == 4
    assert "ids" not in a.descriptor  # 파일명 목록은 manifest 에 남기지 않는다(해시만)


@pytest.mark.parametrize("split", ["val", "test", "holdout"])
def test_calibration_rejects_non_train_dir(tmp_path, split):
    root = tmp_path / "yolo"
    _jpeg(root / split / "images" / "v.jpg", 48, 32)
    appr = _approval(tmp_path, root)
    with pytest.raises(calib.CalibrationLeakError):
        calib.from_image_dir(root / split / "images", n=1, seed=0, hw=(32, 32), approval=appr)


# --- 체크포인트 적재 -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fake_ckpt(net_guard, tmp_path_factory):
    # ultralytics 저장 꼴({"model": half 모델, "ema": None}) 의 랜덤 초기화 nc=1 체크포인트.
    from export import env

    env.apply_offline_env()
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    model = DetectionModel("yolo11n.yaml", nc=1, verbose=False)
    path = tmp_path_factory.mktemp("ckpt") / "best.pt"
    torch.save({"model": model.half(), "ema": None, "epoch": -1}, path)
    return path


def test_checkpoint_sha_mismatch_rejected(fake_ckpt):
    with pytest.raises(checkpoint.CheckpointMismatch):
        checkpoint.load_ultralytics(fake_ckpt, "0" * 64, nc=1)


def test_checkpoint_loads_in_export_form(fake_ckpt):
    sha = realdata.sha256_file(fake_ckpt)
    model = checkpoint.load_ultralytics(fake_ckpt, sha, nc=1, normalize_coords=True, imgsz=(320, 320))
    pixels = checkpoint.load_ultralytics(fake_ckpt, sha, nc=1)
    x = torch.rand(1, 3, 320, 320)
    with torch.no_grad():
        y, p = model(x), pixels(x)
    assert tuple(y.shape) == (1, 5, 2100) and y.dtype == torch.float32
    scale = torch.tensor([320.0, 320.0, 320.0, 320.0]).view(1, 4, 1)
    assert torch.allclose(y[:, :4], p[:, :4] / scale, atol=1e-5)  # head 안에서 정규화(concat 전)
    assert torch.equal(y[:, 4:], p[:, 4:])
    with pytest.raises(ValueError, match="nc"):
        checkpoint.load_ultralytics(fake_ckpt, sha, nc=8)


def test_select_files_deterministic_and_sorted(tmp_path):
    for i in range(10):
        _jpeg(tmp_path / f"i{i:02d}.jpg", 8, 8, seed=i)
    (tmp_path / "note.txt").write_text("x")
    a = realdata.select_files(tmp_path, 4, seed=0)
    assert a == realdata.select_files(tmp_path, 4, seed=0)
    assert a["candidates"] == 10 and len(a["files"]) == 4
    assert [p.name for p in a["files"]] == sorted(p.name for p in a["files"])
    with pytest.raises(ValueError):
        realdata.select_files(tmp_path, 11, seed=0)

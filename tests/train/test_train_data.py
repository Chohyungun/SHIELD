import numpy as np
import pytest
import torch
from PIL import Image
from train_fixtures import classes_yaml

from training.config import AugmentCfg
from training.data import (
    DetectionDataset,
    SplitAccessError,
    calibration_list,
    check_normal_fraction,
    decode_rgb,
    load_class_map,
    load_index,
    make_loader,
    n_train_images,
    select,
)


def test_class_map_loads_and_orders(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(classes_yaml("aihub71447-cmap-v0"))
    cm = load_class_map(p)
    assert cm.version == "aihub71447-cmap-v0"
    assert cm.det_aihub_ids == (202, 203, 204, 205, 206, 301, 302, 303)
    assert len(cm.digest) == 64


@pytest.mark.parametrize(
    "text",
    [
        "class_map_version: 1\nclasses:\n  - {aihub_id: 202, det_index: 0}\n",  # 정수 판본
        "class_map_version: v\nclasses:\n  - {aihub_id: 202, det_index: 1}\n",  # 0 부터 아님
        "class_map_version: v\nclasses:\n  - {aihub_id: 202, det_index: 0}\n  - {aihub_id: 203, det_index: 0}\n",
    ],
)
def test_bad_class_map_is_rejected(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_class_map(p)


def test_index_filters(imported_subset):
    idx = load_index(imported_subset.root, "noniid")
    keys = {it.image_key for it in idx.items}
    assert not any(k.startswith("201_") for k in keys)  # task_det=0 제외
    assert len(idx.items) == imported_subset.n_images - 2  # 201 1장 + 격리 1장
    normals = [it for it in idx.items if it.is_normal]
    assert normals and all(not it.boxes for it in normals)
    assert all(it.boxes for it in idx.items if not it.is_normal)


def test_split_access_guard(imported_subset):
    idx = load_index(imported_subset.root, "noniid")
    assert select(idx, "train", ("s1",))
    assert select(idx, "val", ("s1", "s2", "s3"))
    for split in ("test", "holdout"):
        with pytest.raises(SplitAccessError):
            select(idx, split, ("s1",))
    assert select(idx, "holdout", (), allow_eval_assets=True)
    assert select(idx, "test", ("s2",), allow_eval_assets=True)


def test_n_train_counts_normals(imported_subset):
    idx = load_index(imported_subset.root, "noniid")
    assert n_train_images(idx, "s1") == 6 + 2
    assert n_train_images(idx, "s2") == 6 + 2


def test_normal_fraction_cap(imported_subset):
    idx = load_index(imported_subset.root, "noniid")
    items = select(idx, "train", ("s1",))
    check_normal_fraction(items, 0.30)
    with pytest.raises(ValueError):
        check_normal_fraction(items, 0.10)


def test_calibration_list_is_train_only_and_deterministic(imported_subset):
    idx = load_index(imported_subset.root, "noniid")
    a = calibration_list(idx, ("s1", "s2"), 5, seed=3)
    assert a == calibration_list(idx, ("s1", "s2"), 5, seed=3)
    train_keys = {it.image_key for it in select(idx, "train", ("s1", "s2"))}
    assert len(a) == 5 and set(a) <= train_keys


def _ds(imported_subset, augment=None, split="train", silos=("s1",)):
    idx = load_index(imported_subset.root, "noniid")
    return DetectionDataset(imported_subset.root, select(idx, split, silos), (64, 64), augment)


def test_val_item_shapes(imported_subset):
    ds = _ds(imported_subset, split="val")
    s = ds[(0, 0)]
    assert s["img"].shape == (3, 64, 64) and s["img"].dtype == torch.uint8
    assert s["bboxes"].shape[1] == 4 and s["cls"].shape[1] == 1
    if len(s["bboxes"]):
        assert float(s["bboxes"].min()) >= 0 and float(s["bboxes"].max()) <= 1


def test_augmentation_is_seed_deterministic(imported_subset):
    ds = _ds(imported_subset, AugmentCfg())
    a, b, c = ds[(0, 11)], ds[(0, 11)], ds[(0, 12)]
    assert torch.equal(a["img"], b["img"]) and torch.equal(a["bboxes"], b["bboxes"])
    assert not torch.equal(a["img"], c["img"])


def test_hflip_mirrors_boxes(imported_subset):
    plain = _ds(
        imported_subset, AugmentCfg(hflip=0, hsv_h=0, hsv_s=0, hsv_v=0, scale_min=1, scale_max=1)
    )
    flip = _ds(
        imported_subset, AugmentCfg(hflip=1, hsv_h=0, hsv_s=0, hsv_v=0, scale_min=1, scale_max=1)
    )
    i = next(i for i, it in enumerate(plain.items) if it.boxes)
    p, f = plain[(i, 5)], flip[(i, 5)]
    assert torch.allclose(f["bboxes"][:, 0], 1 - p["bboxes"][:, 0], atol=1e-6)
    assert torch.allclose(f["bboxes"][:, 1:], p["bboxes"][:, 1:], atol=1e-6)


# 프레임 규약 D19(실행 조건): 라벨 크기 · 상자 = EXIF 적용 프레임. 적용 프레임 → 저장 프레임 역변환.
_STORE_FROM_APPLIED = {
    6: Image.Transpose.ROTATE_90,  # 저장 프레임을 시계 방향 90° 돌리면(표지 6) 적용 프레임
    8: Image.Transpose.ROTATE_270,
    3: Image.Transpose.ROTATE_180,
}
_MARK = (255, 0, 0)
_BG = (40, 160, 40)


def _write_exif_image(path, applied: np.ndarray, orientation: int) -> None:
    """적용 프레임 배열을 저장 프레임으로 되돌려 EXIF Orientation 과 함께 PNG 로 쓴다(무손실)."""
    stored = Image.fromarray(applied).transpose(_STORE_FROM_APPLIED[orientation])
    exif = stored.getexif()
    exif[0x0112] = orientation
    stored.save(path, format="PNG", exif=exif.tobytes())


def _applied_with_marker(w: int, h: int, box) -> np.ndarray:
    x, y, bw, bh = (int(round(v)) for v in box)
    arr = np.empty((h, w, 3), np.uint8)
    arr[:] = _BG
    arr[y : y + bh, x : x + bw] = _MARK
    return arr


def _is_mark(px: np.ndarray) -> np.ndarray:
    px = px.astype(int)
    return (px[..., 0] > 200) & (px[..., 1] < 60) & (px[..., 2] < 60)


@pytest.mark.parametrize("orientation", [6, 8, 3])
def test_exif_applied_frame_matches_label(tmp_path, orientation):
    """(a) 로드 크기 = 라벨 크기 (b) 라벨 상자가 마커 픽셀을 가리킨다 — 비대칭 위치라 회전을 틀리면 실패."""
    w, h, box = 48, 32, (4.0, 3.0, 10.0, 6.0)  # 라벨(적용 프레임) 크기 · 상자 xywh
    applied = _applied_with_marker(w, h, box)
    path = tmp_path / f"o{orientation}.png"
    _write_exif_image(path, applied, orientation)
    with Image.open(path) as im:  # 저장 프레임은 적용 프레임과 다르다(시험의 전제)
        raw = np.asarray(im.convert("RGB"))
    out = decode_rgb(path, w, h)
    assert out.shape[1::-1] == (w, h)
    assert np.array_equal(out, applied)
    x, y, bw, bh = (int(v) for v in box)
    assert _is_mark(out[y : y + bh, x : x + bw]).all()
    assert _is_mark(out).sum() == bw * bh
    if raw.shape == out.shape:  # 표지 3: 크기는 같지만 저장 프레임의 그 자리는 마커가 아니다
        assert not _is_mark(raw[y : y + bh, x : x + bw]).any()
    else:
        assert raw.shape[1::-1] == (h, w)


@pytest.mark.parametrize("orientation", [6, 8, 3])
def test_exif_size_mismatch_is_error(tmp_path, orientation):
    """(c) 적용 프레임 크기 ≠ 라벨 크기면 즉시 오류(저장 프레임 크기를 라벨로 적은 경우 포함)."""
    w, h = 48, 32
    path = tmp_path / f"o{orientation}.png"
    _write_exif_image(path, _applied_with_marker(w, h, (4, 3, 10, 6)), orientation)
    with pytest.raises(ValueError, match="EXIF 적용 프레임 크기"):
        decode_rgb(path, w + 1, h)
    if orientation in (6, 8):
        with pytest.raises(ValueError, match="EXIF 적용 프레임 크기"):
            decode_rgb(path, h, w)  # 저장 프레임 크기 = 옛 규칙의 기대값


@pytest.mark.parametrize("orientation", [6, 8, 3])
def test_dataset_boxes_point_at_marker_after_exif(imported_subset, orientation):
    """로더 끝까지(레터박스 · 정규화) 상자가 같은 픽셀을 가리킨다. 결함 이미지도 EXIF 표지를 받는다."""
    ds = _ds(imported_subset, split="val")
    i = next(n for n, it in enumerate(ds.items) if it.boxes and not it.is_normal)
    it = ds.items[i]
    _, bx, by, bw, bh = it.boxes[0]
    applied = _applied_with_marker(it.width, it.height, (bx, by, bw, bh))
    path = imported_subset.root / it.rel_path
    _write_exif_image(path, applied, orientation)  # 확장자는 그대로, PIL 은 내용으로 형식을 읽는다
    s = ds[(i, 0)]
    img = s["img"].permute(1, 2, 0).numpy()
    cx, cy, bw_n, bh_n = (float(v) for v in s["bboxes"][0])
    x0, x1 = (cx - bw_n / 2) * 64, (cx + bw_n / 2) * 64
    y0, y1 = (cy - bh_n / 2) * 64, (cy + bh_n / 2) * 64
    inner = img[int(np.ceil(y0)) + 1 : int(y1) - 1, int(np.ceil(x0)) + 1 : int(x1) - 1]
    assert inner.size and _is_mark(inner).all()


def test_normal_with_exif_is_read_in_applied_frame(imported_subset):
    """정상(상자 없음)도 같은 규칙 — 저장 프레임 예외(32a84d2) 폐기."""
    ds = _ds(imported_subset, split="train")
    i = next(n for n, it in enumerate(ds.items) if it.is_normal)
    it = ds.items[i]
    applied = _applied_with_marker(it.width, it.height, (1, 1, 3, 2))
    path = imported_subset.root / it.rel_path
    _write_exif_image(path, applied, 6)
    assert np.array_equal(decode_rgb(path, it.width, it.height), applied)
    with pytest.raises(ValueError, match="EXIF 적용 프레임 크기"):
        decode_rgb(path, it.height, it.width)
    ds[(i, 0)]


def test_size_mismatch_is_rejected(imported_subset):
    ds = _ds(imported_subset, split="val")
    path = imported_subset.root / ds.items[0].rel_path
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(path, format="JPEG")
    with pytest.raises(ValueError, match="크기"):
        ds[(0, 0)]


def test_loader_order_is_epoch_deterministic(imported_subset):
    ds = _ds(imported_subset, AugmentCfg(), silos=("s1", "s2"))

    def order(epoch):
        return [
            k
            for b in make_loader(ds, 4, seed=0, stream="pooled", epoch=epoch, shuffle=True)
            for k in b["image_keys"]
        ]

    assert order(0) == order(0)
    assert order(0) != order(1)
    assert sorted(order(0)) == sorted(it.image_key for it in ds.items)
    batch = next(iter(make_loader(ds, 4, seed=0, stream="pooled", epoch=0, shuffle=True)))
    assert batch["img"].shape[0] == 4
    assert batch["batch_idx"].shape[0] == batch["cls"].shape[0] == batch["bboxes"].shape[0]


def test_worker_count_does_not_change_batches(imported_subset):
    """E01 설정의 num_workers 4 근거: 증강 난수는 표본 키의 시드에서 나오므로 worker 수와 무관하다."""
    ds = _ds(imported_subset, AugmentCfg(), silos=("s1", "s2"))

    def batches(workers):
        loader = make_loader(
            ds, 4, seed=0, stream="pooled", epoch=1, shuffle=True, num_workers=workers
        )
        return list(loader)

    serial, parallel = batches(0), batches(2)
    assert len(serial) == len(parallel)
    for a, b in zip(serial, parallel, strict=True):
        assert a["image_keys"] == b["image_keys"]
        for k in ("img", "cls", "bboxes", "batch_idx"):
            assert torch.equal(a[k], b[k]), k


def test_train_exclude_drops_only_named_train_items(imported_subset):
    full = load_index(imported_subset.root, "noniid")
    normals = sorted(it.image_key for it in select(full, "train", ("s1",)) if it.is_normal)
    idx = load_index(imported_subset.root, "noniid", train_exclude=normals[:1])
    assert idx.train_excluded == tuple(normals[:1])
    assert {it.image_key for it in full.items} - {it.image_key for it in idx.items} == {normals[0]}
    val_key = select(full, "val", ("s1",))[0].image_key
    for bad in ([val_key], ["없는-키"], normals[:1] * 2):  # val 항목 · 없는 키 · 중복은 거부
        with pytest.raises(ValueError, match="train_exclude"):
            load_index(imported_subset.root, "noniid", train_exclude=bad)

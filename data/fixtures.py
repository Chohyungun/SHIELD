"""합성 fixture 생성기 — 공개 스키마 구조만 따르고 실데이터는 0 바이트.

클래스 표 · 필드 구조 · ZIP 이름 꼴만 공개 정보(AI Hub 공개 페이지 · 공개 데이터셋 ZIP 이름)
에서 가져오고, 파일명 uuid · 좌표 · 날짜 · 픽셀은 seed 로 만든다. 모든 문서의 info.description
에 SYNTHETIC 표식을 넣는다.

숨은 정답: 가상 선박(ship_id) · 세션(session_id) 을 먼저 만들고 세션마다 token2 · part · 시각
구간 · 클래스를 준다. 실데이터에는 이런 정답이 없다 — 묶음 복원 시험에서만 쓰는 비대칭이다.

결함 주입(faults): 감사 항목마다 하나 이상. 주입마다 ledger 에 (fault, scope, ref, expect) 를
남기고, 감사 시험은 "감사가 찾은 (ref, code) 집합 == ledger" 를 확인한다. 문서 전체를 망가뜨리는
결함은 전용 미끼(decoy) 문서에 넣어 다른 결함과 섞이지 않게 한다.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import struct
import sys
import unicodedata
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data.archives import ArchiveRules, load_archive_rules
from data.class_map import ClassMap, load_class_map
from data.schema import TIME_FORMAT

FIXTURE_VERSION = "a-fixture-v1"
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
SYNTHETIC_DESCRIPTION = "SYNTHETIC fixture - not AI Hub data"
LICENSE = {"id": 1, "name": "CC BY-NC", "url": "http://creativecommons.org/licenses/by-nc-sa/2.0/"}
BASE_TIME = datetime(2000, 1, 1)
NOVA_DATA_ROOT = Path.home() / "nova508_data"
NOVA_DATA_CAP = 5 * 1024**3


class FixtureTooLarge(Exception):
    pass


@dataclass(frozen=True)
class FixtureSpec:
    n_ships: int = 4
    sessions_per_ship: int = 6
    images_per_session: tuple[int, int] = (2, 5)
    doc_form: str = "per_image"  # per_image | per_class
    member_layout: str = "flat"  # flat | nested | rooted
    member_name_encoding: str = "utf8"  # utf8 | cp949 | nfd
    archive_name_nfd: bool = False
    validation_frac: float = 0.2
    image_size: tuple[int, int] = (96, 43)
    image_level_geom: str = "empty"  # empty | absent | full
    second_annotation_frac: float = 0.2
    omit_archives: tuple[str, ...] = ()
    make_images: bool = False
    faults: tuple[tuple[str, int], ...] = ()


@dataclass
class FixtureLedger:
    fixture_version: str
    seed: int
    spec: dict
    images: list[dict] = field(default_factory=list)
    faults: list[dict] = field(default_factory=list)
    label_archives: list[str] = field(default_factory=list)
    image_archives: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, indent=1) + "\n"


# --------------------------------------------------------------------------- ZIP 쓰기


class _LegacyNameInfo(zipfile.ZipInfo):
    """UTF-8 플래그 없이 cp949 바이트로 이름을 쓰는 ZipInfo(구형 한글 ZIP 흉내)."""

    def _encodeFilenameFlags(self):  # zipfile 내부 훅 이름
        return self.filename.encode("cp949"), self.flag_bits & ~0x800


def write_zip(path: Path, members, *, name_encoding: str = "utf8", stored: bool = False) -> None:
    """결정적 ZIP 쓰기. members = [(name, bytes)] 또는 [(name, bytes, stored_bool)]."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for item in members:
            name, data = item[0], item[1]
            member_stored = item[2] if len(item) > 2 else stored
            if name_encoding == "nfd":
                name = unicodedata.normalize("NFD", name)
            cls = _LegacyNameInfo if name_encoding == "cp949" and not name.isascii() else zipfile.ZipInfo
            info = cls(name, date_time=FIXED_ZIP_TIME)
            info.create_system = 3
            if name.endswith("/"):
                info.external_attr = (0o40755 << 16) | 0x10
                info.compress_type = zipfile.ZIP_STORED
            else:
                info.external_attr = 0o644 << 16
                info.compress_type = zipfile.ZIP_STORED if member_stored else zipfile.ZIP_DEFLATED
            zf.writestr(info, data)


def corrupt_member(path: Path, member_name: str) -> None:
    """멤버 데이터의 첫 바이트를 뒤집어 CRC 를 깨뜨린다(stored 멤버에 쓴다)."""
    from data.zipio import list_members

    with zipfile.ZipFile(path) as zf:
        (entry,) = [e for e in list_members(zf) if e.name == unicodedata.normalize("NFC", member_name)]
        offset = entry.info.header_offset
    with open(path, "r+b") as fh:
        fh.seek(offset)
        header = fh.read(30)
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        data_at = offset + 30 + name_len + extra_len
        fh.seek(data_at)
        byte = fh.read(1)
        fh.seek(data_at)
        fh.write(bytes([byte[0] ^ 0xFF]))


# --------------------------------------------------------------------------- 기하


def _shoelace(flat) -> float:
    xs, ys = flat[0::2], flat[1::2]
    n = len(xs)
    return 0.5 * sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))


def _finish_geometry(ann: dict) -> None:
    flat = ann["segmentation"]
    xs, ys = flat[0::2], flat[1::2]
    x0, y0 = min(xs), min(ys)
    ann["bbox"] = [round(x0, 1), round(y0, 1), round(max(xs) - x0, 1), round(max(ys) - y0, 1)]
    ann["area"] = round(abs(_shoelace(flat)), 2)


def _random_polygon(rng: random.Random, w: int, h: int) -> list[float]:
    k = rng.randint(4, 12)
    cx, cy = rng.uniform(15, w - 15), rng.uniform(10, h - 10)
    r = rng.uniform(4, 8)
    angles = sorted(rng.uniform(0, 6.283185307179586) for _ in range(k))
    pts = []
    for a in angles:
        rr = r * rng.uniform(0.7, 1.0)
        x = min(max(cx + rr * np.cos(a), 0.0), float(w))
        y = min(max(cy + rr * np.sin(a), 0.0), float(h))
        pts += [round(float(x), 1), round(float(y), 1)]
    return pts


# --------------------------------------------------------------------------- 계획


@dataclass
class _Image:
    file_name: str
    width: int | None
    height: int | None
    date_captured: str
    license: int
    annotations: list[dict]
    true_class: int
    part: str
    token2: str
    session_id: int
    ship_id: int
    official_split: str
    archive: str
    decoy: bool = False
    extra: dict = field(default_factory=dict)  # 직렬화 때 이미지 객체에 덧쓰는 필드(삭제는 None)

    @property
    def stem(self) -> str:
        return self.file_name.rsplit(".", 1)[0]


@dataclass
class _Decoy:
    archive: str
    images: list[_Image]
    mod: str
    member: str = ""


def _archive_for(cls_id: int, part: str, split: str, kind: str, rules: ArchiveRules) -> str:
    prefix = next(p for p, m in rules.prefixes.items()
                  if m["official_split"] == split and m["kind"] == kind)
    if cls_id == rules.normal_class:
        return f"{prefix}_{rules.normal_group}_{part}.zip"
    for group, subs in rules.defect_groups.items():
        for sub, cid in subs.items():
            if cid == cls_id:
                return f"{prefix}_{group}_{sub}.zip"
    raise KeyError(cls_id)


def _uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


class _Builder:
    def __init__(self, spec: FixtureSpec, seed: int, cmap: ClassMap, rules: ArchiveRules):
        self.spec, self.seed, self.cmap, self.rules = spec, seed, cmap, rules
        self.rng = random.Random(seed)
        self.frng = random.Random(seed * 7919 + 17)  # 결함 주입은 별도 흐름 — 기본 계획 불변
        self.w, self.h = spec.image_size
        self.images: list[_Image] = []
        self.decoys: list[_Decoy] = []
        self.faults: list[dict] = []
        self._faulted: set[str] = set()

    # ---- 기본 계획
    def image_level_annotation(self, cls_id: int, part: str) -> dict:
        quality = "양품" if cls_id == self.cmap.background_id else "불량품"
        ann = {"category_id": cls_id, "attributes": {"part": part, "quality": quality},
               "iscrowd": 0}
        mode = self.spec.image_level_geom
        if mode == "empty":
            ann.update(segmentation=[], bbox=[], area=0.0)
        elif mode == "full":
            ann.update(segmentation=[], bbox=[0, 0, self.w, self.h], area=float(self.w * self.h))
        elif mode != "absent":
            raise ValueError(f"image_level_geom: {mode}")
        return ann

    def polygon_annotation(self, rng: random.Random, cls_id: int, part: str) -> dict:
        ann = {"category_id": cls_id, "attributes": {"part": part, "quality": "불량품"},
               "iscrowd": 0, "segmentation": _random_polygon(rng, self.w, self.h)}
        _finish_geometry(ann)
        return ann

    def plan(self) -> None:
        rng, rules = self.rng, self.rules
        slots = [(self.cmap.background_id, p) for p in rules.parts]
        slots += [(cid, None) for cid in self.cmap.ids if cid != self.cmap.background_id]
        n_sessions = self.spec.n_ships * self.spec.sessions_per_ship
        lo, hi = self.spec.images_per_session
        for s in range(n_sessions):
            ship = s // self.spec.sessions_per_ship + 1
            cls_id, part = slots[s % len(slots)]
            part = part or rng.choice(rules.parts)
            token2 = str(10 + ship)
            t = BASE_TIME + timedelta(days=s, hours=rng.randint(8, 16), minutes=rng.randint(0, 59))
            for _ in range(rng.randint(lo, hi)):
                t += timedelta(seconds=rng.randint(20, 300))
                split = "Validation" if rng.random() < self.spec.validation_frac else "Training"
                if self.cmap.by_id[cls_id].label_kind == "image":
                    anns = [self.image_level_annotation(cls_id, part)]
                else:
                    anns = [self.polygon_annotation(rng, cls_id, part)]
                    if rng.random() < self.spec.second_annotation_frac:
                        anns.append(self.polygon_annotation(rng, cls_id, part))
                self.images.append(
                    _Image(
                        file_name=f"{cls_id}_{token2}_{_uuid(rng)}.jpg", width=self.w,
                        height=self.h, date_captured=t.strftime(TIME_FORMAT), license=1,
                        annotations=anns, true_class=cls_id, part=part, token2=token2,
                        session_id=s, ship_id=ship, official_split=split,
                        archive=_archive_for(cls_id, part, split, "label", rules),
                    )
                )
        omit = {unicodedata.normalize("NFC", a) for a in self.spec.omit_archives}
        self.images = [img for img in self.images if img.archive not in omit]

    # ---- 결함 주입
    def pick(self, kind: str, pred) -> _Image:
        cands = [img for img in self.images if not img.decoy and img.file_name not in self._faulted
                 and pred(img)]
        if not cands:
            raise ValueError(f"fixture: no candidate image for fault {kind}")
        img = cands[self.frng.randrange(len(cands))]
        self._faulted.add(img.file_name)
        return img

    def record(self, kind, scope, ref, expect, also=()):
        self.faults.append({"fault": kind, "scope": scope, "ref": ref, "expect": sorted(expect),
                            "also": [{"scope": s, "ref": r, "expect": sorted(e)} for s, r, e in also]})

    def decoy(self, kind: str, n_images: int = 1, archive: str | None = None) -> _Decoy:
        archive = archive or _archive_for(204, "갑판", "Training", "label", self.rules)
        imgs = []
        for _ in range(n_images):
            imgs.append(
                _Image(file_name=f"204_99_{_uuid(self.frng)}.jpg", width=self.w, height=self.h,
                       date_captured=BASE_TIME.strftime(TIME_FORMAT), license=1,
                       annotations=[self.polygon_annotation(self.frng, 204, "갑판")],
                       true_class=204, part="갑판", token2="99", session_id=-1, ship_id=-1,
                       official_split="Training", archive=archive, decoy=True)
            )
        d = _Decoy(archive=archive, images=imgs, mod=kind)
        d.member = self.member_name(archive, imgs[0].stem)
        self.decoys.append(d)
        return d

    def inject(self) -> None:
        for kind, count in self.spec.faults:
            if kind not in FAULT_KINDS:
                raise ValueError(f"fixture: unknown fault kind {kind!r}")
            for _ in range(count):
                getattr(self, f"_fault_{kind}")()

    def _is_poly(self, img):
        return self.cmap.by_id[img.true_class].label_kind == "polygon"

    def _is_normal(self, img):
        return img.true_class == self.cmap.background_id

    def _is_cls(self, img):
        return img.true_class in self.cmap.classification_ids

    def _img_fault(self, kind, pred, expect):
        img = self.pick(kind, pred)
        return img, (lambda: self.record(kind, "image", img.file_name, expect))

    # 이미지 단위 결함 ------------------------------------------------------------------
    def _fault_ann_unknown_category(self):
        img, rec = self._img_fault("ann_unknown_category", self._is_poly,
                                   ["A02.ann_unknown_category"])
        extra = json.loads(json.dumps(img.annotations[0]))
        extra["category_id"] = 999
        img.annotations.append(extra)
        rec()

    def _fault_category_id_str(self):
        img, rec = self._img_fault("category_id_str", lambda i: True, ["A01.category_id_str"])
        for a in img.annotations:
            a["category_id"] = str(a["category_id"])
        rec()

    def _fault_image_no_annotation(self):
        img, rec = self._img_fault("image_no_annotation", lambda i: True,
                                   ["A04.image_no_annotation"])
        img.annotations.clear()
        rec()

    def _fault_dup_file_name_cross_split(self):
        img = self.pick("dup_file_name_cross_split", lambda i: True)
        other = "Validation" if img.official_split == "Training" else "Training"
        twin = _Image(**{**img.__dict__, "annotations": json.loads(json.dumps(img.annotations)),
                         "official_split": other,
                         "archive": _archive_for(img.true_class, img.part, other, "label",
                                                 self.rules)})
        self.images.append(twin)
        self._faulted.add(twin.file_name)
        self.record("dup_file_name_cross_split", "image", img.file_name,
                    ["A05.dup_file_name", "A05.cross_split_file_name"])

    def _poly_fault(self, kind, expect, mutate, pred=None):
        img = self.pick(kind, pred or self._is_poly)
        mutate(img, img.annotations[0])
        self.record(kind, "image", img.file_name, expect)

    def _fault_poly_odd_length(self):
        self._poly_fault("poly_odd_length", ["A09.poly_odd_length", "A03.polygon_class_bbox_only"],
                         lambda img, a: a["segmentation"].pop())

    def _fault_poly_too_few(self):
        def mutate(img, a):
            a["segmentation"] = a["segmentation"][:4]
        self._poly_fault("poly_too_few", ["A09.poly_too_few_points", "A03.polygon_class_bbox_only"],
                         mutate)

    def _vertex_fault(self, kind, expect, axis, value):
        def mutate(img, a):
            a["segmentation"][axis] = value(img)
            _finish_geometry(a)
        self._poly_fault(kind, expect, mutate)

    def _fault_oob_within_tol(self):
        self._vertex_fault("oob_within_tol", ["A09.oob_clipped"], 0, lambda img: img.width + 1.5)

    def _fault_oob_beyond_tol(self):
        self._vertex_fault("oob_beyond_tol", ["A09.oob"], 0, lambda img: img.width + 50.0)

    def _fault_negative_within_tol(self):
        self._vertex_fault("negative_within_tol", ["A09.oob_clipped"], 1, lambda img: -1.0)

    def _fault_bbox_mismatch(self):
        def mutate(img, a):
            a["bbox"][0] = round(a["bbox"][0] + 2.0, 1)
            a["bbox"][2] = round(a["bbox"][2] - 2.0, 1)
        self._poly_fault("bbox_mismatch", ["A09.bbox_env_mismatch"], mutate,
                         pred=lambda i: self._is_poly(i) and i.annotations[0]["bbox"][2] >= 4.0)

    def _fault_area_mismatch(self):
        def mutate(img, a):
            a["area"] = round(a["area"] * 1.1 + 1.0, 2)
        self._poly_fault("area_mismatch", ["A09.area_mismatch"], mutate)

    def _fault_polygon_class_no_geometry(self):
        def mutate(img, a):
            a["segmentation"], a["bbox"] = [], []
        self._poly_fault("polygon_class_no_geometry", ["A03.polygon_class_no_geometry"], mutate)

    def _fault_rle(self):
        def mutate(img, a):
            a["segmentation"] = {"counts": "synthetic", "size": [img.height, img.width]}
        self._poly_fault("rle", ["A03.rle"], mutate)

    def _fault_poly_closed_duplicate(self):
        def mutate(img, a):
            a["segmentation"] += a["segmentation"][:2]
        self._poly_fault("poly_closed_duplicate", ["A09.poly_closed_duplicate"], mutate)

    def _fault_normal_with_defect(self):
        img = self.pick("normal_with_defect", self._is_normal)
        img.annotations.append(self.polygon_annotation(self.frng, 204, img.part))
        self.record("normal_with_defect", "image", img.file_name, ["A07.normal_with_defect"])

    def _fault_image_level_with_polygon(self):
        img = self.pick("image_level_with_polygon", self._is_cls)
        img.annotations.append(self.polygon_annotation(self.frng, 202, img.part))
        self.record("image_level_with_polygon", "image", img.file_name,
                    ["A07.image_level_with_polygon_class"])

    def _fault_quality_mismatch(self):
        img = self.pick("quality_mismatch", self._is_normal)
        img.annotations[0]["attributes"]["quality"] = "불량품"
        self.record("quality_mismatch", "image", img.file_name, ["A07.quality_mismatch"])

    def _fault_part_invalid(self):
        img = self.pick("part_invalid", lambda i: not self._is_normal(i))
        for a in img.annotations:
            a["attributes"]["part"] = "조타실"
        self.record("part_invalid", "image", img.file_name, ["A08.part_invalid"])

    def _fault_part_mixed(self):
        img = self.pick("part_mixed", self._is_poly)
        other = next(p for p in self.rules.parts if p != img.part)
        extra = self.polygon_annotation(self.frng, img.true_class, other)
        img.annotations.append(extra)
        self.record("part_mixed", "image", img.file_name, ["A08.part_mixed"])

    def _fault_part_archive_mismatch(self):
        img = self.pick("part_archive_mismatch", self._is_normal)
        other = next(p for p in self.rules.parts if p != img.part)
        for a in img.annotations:
            a["attributes"]["part"] = other
        self.record("part_archive_mismatch", "image", img.file_name, ["A08.part_archive_mismatch"])

    def _fault_date_invalid(self):
        img = self.pick("date_invalid", lambda i: True)
        img.date_captured = img.date_captured.replace("-", "/")
        self.record("date_invalid", "image", img.file_name, ["A11.date_invalid"])

    def _fault_fname_pattern(self):
        img = self.pick("fname_pattern", lambda i: True)
        img.file_name = f"bad-name-{_uuid(self.frng)[:8]}.jpg"
        self._faulted.add(img.file_name)
        self.record("fname_pattern", "image", img.file_name, ["A12.fname_pattern"])

    def _fault_fname_prefix_mismatch(self):
        img = self.pick("fname_prefix_mismatch", self._is_poly)
        wrong = 205 if img.true_class != 205 else 204
        img.file_name = f"{wrong}{img.file_name[3:]}"
        self._faulted.add(img.file_name)
        self.record("fname_prefix_mismatch", "image", img.file_name, ["A12.fname_prefix_mismatch"])

    def _fault_license_ref(self):
        img = self.pick("license_ref", lambda i: True)
        img.license = 7
        self.record("license_ref", "image", img.file_name, ["A15.license_ref"])

    def _fault_dup_annotation_id(self):
        img = self.pick("dup_annotation_id", self._is_poly)
        twin = json.loads(json.dumps(img.annotations[0]))
        img.annotations[0]["_id"] = twin["_id"] = 900
        img.annotations.append(twin)
        self.record("dup_annotation_id", "image", img.file_name, ["A04.dup_annotation_id"])

    def _fault_ann_field_category_missing(self):
        img = self.pick("ann_field_category_missing", self._is_poly)
        extra = json.loads(json.dumps(img.annotations[0]))
        del extra["category_id"]
        img.annotations.append(extra)
        self.record("ann_field_category_missing", "image", img.file_name, ["A01.ann_field"])

    def _fault_image_field_width(self):
        img = self.pick("image_field_width", lambda i: True)
        img.extra["width"] = None
        self.record("image_field_width", "image", img.file_name, ["A01.image_field"])

    # 문서 단위 결함(미끼 문서) ---------------------------------------------------------
    def _doc_fault(self, kind, expect, image_expect=(), n_images=1):
        d = self.decoy(kind, n_images)
        ref = f"{d.archive}::{d.member}"
        also = [("image", img.file_name, image_expect) for img in d.images] if image_expect else []
        self.record(kind, "doc", ref, expect, also)
        return d

    def _fault_json_decode(self):
        self._doc_fault("json_decode", ["A01.json_decode"])

    def _fault_missing_key(self):
        self._doc_fault("missing_key", ["A01.missing_key"])

    def _fault_crc_corrupt(self):
        self._doc_fault("crc_corrupt", ["A16.crc_error"])

    def _fault_zero_byte_member(self):
        self._doc_fault("zero_byte_member", ["A16.zero_byte_member"])

    def _fault_cat_name_mismatch(self):
        self._doc_fault("cat_name_mismatch", ["A02.cat_name_mismatch"])

    def _fault_cat_name_ws(self):
        self._doc_fault("cat_name_ws", ["A02.cat_name_ws"])

    def _fault_cat_def_unknown_id(self):
        self._doc_fault("cat_def_unknown_id", ["A02.cat_unknown_id"])

    def _fault_ann_category_undefined(self):
        self._doc_fault("ann_category_undefined", ["A02.cat_incomplete"],
                        ["A04.ann_category_undefined"])

    def _fault_encoding_fallback(self):
        self._doc_fault("encoding_fallback", ["A01.encoding_fallback"])

    def _fault_orphan_annotation(self):
        self._doc_fault("orphan_annotation", ["A04.orphan_annotation"], ["A04.orphan_in_doc"])

    def _fault_dup_image_id(self):
        self._doc_fault("dup_image_id", ["A04.dup_image_id"], ["A04.ambiguous_image_id"],
                        n_images=2)

    # ZIP 단위 결함 ---------------------------------------------------------------------
    def _fault_non_json_member(self):
        d = _Decoy(archive=_archive_for(303, "갑판", "Training", "label", self.rules), images=[],
                   mod="non_json_member", member=self.member_name(
                       _archive_for(303, "갑판", "Training", "label", self.rules), "readme", ".txt"))
        self.decoys.append(d)
        self.record("non_json_member", "doc", f"{d.archive}::{d.member}", ["A16.non_json_member"])

    def _fault_archive_unparsed(self):
        d = self.decoy("archive_unparsed", archive="TL_기타_자료.zip")
        for img in d.images:
            img.official_split = "unknown"
        self.record("archive_unparsed", "archive", "TL_기타_자료.zip",
                    ["A16.archive_name_unparsed"])

    # ---- 직렬화
    def member_name(self, archive: str, stem: str, ext: str = ".json") -> str:
        if self.spec.member_layout == "nested":
            return f"{archive[:-4]}/{stem}{ext}"
        if self.spec.member_layout == "rooted":  # 실데이터(1024e probe): 멤버 이름이 "/" 로 시작
            return f"/{stem}{ext}"
        if self.spec.member_layout != "flat":
            raise ValueError(f"member_layout: {self.spec.member_layout}")
        return f"{stem}{ext}"

    def categories(self) -> list[dict]:
        return [{"supercategory": self.cmap.supercategory, "id": c.aihub_id, "name": c.name_ko}
                for c in self.cmap.classes]

    def image_obj(self, img: _Image, image_id: int) -> dict:
        obj = {"id": image_id, "file_name": img.file_name, "width": img.width,
               "height": img.height, "license": img.license, "date_captured": img.date_captured}
        for k, v in img.extra.items():
            if v is None:
                obj.pop(k, None)
            else:
                obj[k] = v
        return obj

    def doc_bytes(self, images: list[_Image], *, mod: str = "") -> bytes:
        cats = self.categories()
        imgs, anns = [], []
        next_ann = 1
        for idx, img in enumerate(images, start=1):
            image_id = 1 if mod == "dup_image_id" else idx
            imgs.append(self.image_obj(img, image_id))
            for a in img.annotations:
                a = dict(a)
                ann_id = a.pop("_id", next_ann)
                next_ann += 1
                anns.append({"id": ann_id, "image_id": image_id, **a})
        if mod == "orphan_annotation":
            anns.append({**anns[0], "id": next_ann, "image_id": 999})
        if mod == "cat_name_mismatch":
            cats = [dict(c, name="핀 홀") if c["id"] == 204 else c for c in cats]
        elif mod == "cat_name_ws":
            cats = [dict(c, name="핀홀 ") if c["id"] == 204 else c for c in cats]
        elif mod == "cat_def_unknown_id":
            cats = cats + [{"supercategory": self.cmap.supercategory, "id": 999, "name": "기타"}]
        elif mod == "ann_category_undefined":
            cats = [c for c in cats if c["id"] != 204]
        doc = {
            "info": {"name": "SYNTHETIC fixture", "url": "", "description": SYNTHETIC_DESCRIPTION,
                     "version": "1.0", "contributor": "SYNTHETIC", "date_created": "2000-01-01"},
            "images": imgs,
            "licenses": [dict(LICENSE)],
            "categories": cats,
            "annotations": anns,
        }
        if mod == "missing_key":
            del doc["annotations"]
        text = json.dumps(doc, ensure_ascii=False)
        if mod == "json_decode":
            return text[: len(text) // 2].encode("utf-8")
        if mod == "zero_byte_member":
            return b""
        return text.encode("cp949" if mod == "encoding_fallback" else "utf-8")

    def write(self, root: Path) -> FixtureLedger:
        spec, rules = self.spec, self.rules
        by_archive: dict[str, list] = {}
        for name in _all_label_archives(rules, spec):
            by_archive.setdefault(name, [])
        corrupt: list[tuple[str, str]] = []
        main = [img for img in self.images if not img.decoy]
        if spec.doc_form == "per_image":
            for img in main:
                member = self.member_name(img.archive, img.stem)
                by_archive[img.archive].append((member, self.doc_bytes([img])))
        elif spec.doc_form == "per_class":
            for archive in list(by_archive):
                imgs = [img for img in main if img.archive == archive]
                member = self.member_name(archive, archive[:-4])
                by_archive[archive].append((member, self.doc_bytes(imgs)))
        else:
            raise ValueError(f"doc_form: {spec.doc_form}")
        for d in self.decoys:
            entries = by_archive.setdefault(d.archive, [])
            if d.mod == "non_json_member":
                entries.append((d.member, b"SYNTHETIC readme\n"))
                continue
            data = self.doc_bytes(d.images, mod=d.mod)
            if d.mod == "crc_corrupt":
                entries.append((d.member, data, True))
                corrupt.append((d.archive, d.member))
            else:
                entries.append((d.member, data))

        label_dir = root / "labels"
        written = []
        for archive, members in sorted(by_archive.items()):
            fname = unicodedata.normalize("NFD", archive) if spec.archive_name_nfd else archive
            write_zip(label_dir / fname, members, name_encoding=spec.member_name_encoding)
            written.append(archive)
        for archive, member in corrupt:
            fname = unicodedata.normalize("NFD", archive) if spec.archive_name_nfd else archive
            corrupt_member(label_dir / fname, member)

        image_archives = []
        if spec.make_images:
            image_archives = self.write_images(root / "images")

        ledger = FixtureLedger(FIXTURE_VERSION, self.seed, _spec_dict(spec))
        for img in self.images + [i for d in self.decoys for i in d.images]:
            ledger.images.append({
                "image_key": img.file_name, "archive": img.archive,
                "member": self.member_name(img.archive, img.stem if spec.doc_form == "per_image"
                                           or img.decoy else img.archive[:-4]),
                "official_split": img.official_split, "class_ids": [img.true_class],
                "part": img.part, "token2": img.token2, "session_id": img.session_id,
                "ship_id": img.ship_id, "decoy": img.decoy,
            })
        ledger.faults = self.faults + [
            {"fault": "omit_archive", "scope": "archive", "ref": a, "expect": ["A16.archive_missing"],
             "also": []}
            for a in sorted(unicodedata.normalize("NFC", x) for x in spec.omit_archives)
        ]
        ledger.label_archives = written
        ledger.image_archives = image_archives
        root.mkdir(parents=True, exist_ok=True)
        (root / "ledger.json").write_text(ledger.to_json(), encoding="utf-8")
        return ledger

    def write_images(self, image_dir: Path) -> list[str]:
        by_archive: dict[str, list] = {}
        for img in self.images:
            if img.decoy:
                continue
            arc = _archive_for(img.true_class, img.part, img.official_split, "image", self.rules)
            by_archive.setdefault(arc, []).append(
                (self.member_name(arc, img.stem, ".jpg"), self.jpeg_bytes(img), True))
        names = []
        for arc, members in sorted(by_archive.items()):
            write_zip(image_dir / arc, members, name_encoding=self.spec.member_name_encoding)
            names.append(arc)
        return names

    def jpeg_bytes(self, img: _Image) -> bytes:
        seed = int.from_bytes(img.file_name.encode("utf-8")[-8:].ljust(8, b"\0"), "little")
        noise = np.random.default_rng(seed).integers(90, 160, size=(self.h, self.w, 3),
                                                     dtype=np.uint8)
        im = Image.fromarray(noise, "RGB")
        draw = ImageDraw.Draw(im)
        for a in img.annotations:
            seg = a.get("segmentation")
            if isinstance(seg, list) and len(seg) >= 6 and len(seg) % 2 == 0:
                draw.polygon([(seg[i], seg[i + 1]) for i in range(0, len(seg), 2)],
                             fill=(200, 40, 40))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return buf.getvalue()


AUDIT_ROW_PARTS = ("갑판", "기관실", "선미", "선수", "선실", "엔진커버", "외판", "탱크", "파이프",
                   "해치커버")


def make_audit_rows(groups_per_class: dict[int, int], images_per_group: int = 3, seed: int = 0,
              validation_frac: float = 0.2, sizes: dict[tuple[int, int], int] | None = None):
    """분할 · 서브셋 시험용 합성 감사 행(ImageAudit) — ZIP 없이 감사 결과 꼴만 만든다.

    숨은 세션 하나 = R2 로 복원될 묶음 하나.

    세션 g 는 token2 = 10 + g % 7, part = AUDIT_ROW_PARTS[g % 10], 날짜 = 2000-01-01 + g 일 09시,
    이미지 간격 2분.
    sizes[(class, k)] 로 특정 세션의 이미지 수를 바꾼다. 돌려주는 값: (rows, {image_key: session}).
    """
    from data.audit import ImageAudit

    rng = random.Random(seed)
    rows, sessions = [], {}
    g = 0
    for cid in sorted(groups_per_class):
        role = "background" if cid == 101 else ("cls" if cid in (201, 207) else "det")
        for k in range(groups_per_class[cid]):
            token2, part = str(10 + g % 7), AUDIT_ROW_PARTS[g % 10]
            day = BASE_TIME + timedelta(days=g, hours=9)
            for i in range(sizes.get((cid, k), images_per_group) if sizes else images_per_group):
                key = f"{cid}_{token2}_{uuid.UUID(int=rng.getrandbits(128), version=4)}.jpg"
                split = "Validation" if rng.random() < validation_frac else "Training"
                rows.append(ImageAudit(
                    image_key=key, doc_ref=f"Z.zip::{key[:-4]}.json", archive="Z.zip",
                    member=f"{key[:-4]}.json", label_member_sha256=f"{rng.getrandbits(256):064x}",
                    official_split=split, width=96, height=43, license=1,
                    date_captured=(day + timedelta(minutes=2 * i)).strftime("%Y-%m-%d %H:%M:%S"),
                    fname_prefix=str(cid), fname_token2=token2, fname_uuid=key[-40:-4],
                    category_ids=(cid,), n_annotations=1, part=part,
                    quality="양품" if cid == 101 else "불량품",
                    task_det=int(role != "cls"), task_cls=1, quarantine="",
                    det_boxes=((0, 1.0, 1.0, 2.0, 2.0),) if role == "det" else (),
                    poly_sig=f"{rng.getrandbits(64):016x}" if role == "det" else "",
                ))
                sessions[key] = (cid, k)
            g += 1
    return rows, sessions


FAULT_KINDS = (
    "ann_unknown_category", "category_id_str", "image_no_annotation", "dup_file_name_cross_split",
    "poly_odd_length", "poly_too_few", "oob_within_tol", "oob_beyond_tol", "negative_within_tol",
    "bbox_mismatch", "area_mismatch", "polygon_class_no_geometry", "rle", "poly_closed_duplicate",
    "normal_with_defect", "image_level_with_polygon", "quality_mismatch", "part_invalid",
    "part_mixed", "part_archive_mismatch", "date_invalid", "fname_pattern",
    "fname_prefix_mismatch", "license_ref", "dup_annotation_id", "ann_field_category_missing",
    "image_field_width", "json_decode", "missing_key", "crc_corrupt", "zero_byte_member",
    "cat_name_mismatch", "cat_name_ws", "cat_def_unknown_id", "ann_category_undefined",
    "encoding_fallback", "orphan_annotation", "dup_image_id", "non_json_member", "archive_unparsed",
)


def _all_label_archives(rules: ArchiveRules, spec: FixtureSpec) -> list[str]:
    from data.archives import expected_inventory

    omit = {unicodedata.normalize("NFC", a) for a in spec.omit_archives}
    return [a for a in expected_inventory(rules, "label") if a not in omit]


def _spec_dict(spec: FixtureSpec) -> dict:
    d = asdict(spec)
    d["images_per_session"] = list(spec.images_per_session)
    d["image_size"] = list(spec.image_size)
    d["omit_archives"] = list(spec.omit_archives)
    d["faults"] = [list(f) for f in spec.faults]
    return d


def estimate_bytes(spec: FixtureSpec) -> int:
    n = spec.n_ships * spec.sessions_per_ship * spec.images_per_session[1]
    return n * (1500 + (4000 if spec.make_images else 0))


def make_synthetic_dataset(root: str | Path, spec: FixtureSpec, seed: int, *,
                           max_bytes: int = 200 * 1024**2) -> FixtureLedger:
    """root/labels/*.zip(라벨), root/images/*.zip(make_images 때 원천), root/ledger.json 을 쓴다."""
    if estimate_bytes(spec) > max_bytes:
        raise FixtureTooLarge(f"estimated {estimate_bytes(spec)} bytes > {max_bytes}")
    builder = _Builder(spec, seed, load_class_map(), load_archive_rules())
    builder.plan()
    builder.inject()
    return builder.write(Path(root))


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="합성 fixture 생성(실데이터 0)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--doc-form", default="per_image", choices=("per_image", "per_class"))
    ap.add_argument("--member-layout", default="flat", choices=("flat", "nested"))
    ap.add_argument("--n-ships", type=int, default=4)
    ap.add_argument("--make-images", action="store_true")
    args = ap.parse_args(argv)
    out = args.out.expanduser().resolve()
    allowed = (NOVA_DATA_ROOT / "synthetic").resolve()
    if allowed not in out.parents and out != allowed:
        print(f"거부: --out 은 {allowed} 아래여야 한다", file=sys.stderr)
        return 2
    if out.exists() and any(out.iterdir()):
        print(f"거부: {out} 가 비어 있지 않다(덮어쓰기 금지)", file=sys.stderr)
        return 2
    spec = FixtureSpec(n_ships=args.n_ships, doc_form=args.doc_form,
                       member_layout=args.member_layout, make_images=args.make_images)
    if _dir_size(NOVA_DATA_ROOT) + estimate_bytes(spec) > NOVA_DATA_CAP:
        print("거부: ~/nova508_data 합계 5 GB 상한 초과 예상", file=sys.stderr)
        return 2
    ledger = make_synthetic_dataset(out, spec, args.seed)
    print(f"{out}: 이미지 {len(ledger.images)}, 라벨 ZIP {len(ledger.label_archives)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

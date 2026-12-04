"""라벨 단계(라벨 ZIP 만) 감사기 — 라벨 감사 규칙.

입력은 라벨 ZIP 경로 목록이다. ZIP 을 해제하지 않고 멤버 단위로 읽어 파싱(data.schema)하고,
클래스 맵 · 좌표 · 속성 · 파일명 · 전역 식별 검사를 더해 Issue 목록 · 이미지 표 · 집계 요약을 낸다.

산출물 경계: `summary` 에는 파일명 · 좌표 · doc_ref 가 없다(저장소 보고서에 인용 가능).
`issues` · `images` 는 파일 단위 상세이며 실데이터 실행에서는 Drive 작업 폴더에만 둔다.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path, PurePosixPath

import yaml

from data.archives import ArchiveRules, inventory_diff, load_archive_rules, parse_archive_name
from data.class_map import ClassMap, load_class_map
from data.schema import AnnotationRecord, ParsedDoc, ParseIssue, parse_label_doc
from data.zipio import MemberReadError, list_members, read_member

AUDIT_VERSION = "a-audit-l-v1"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "data" / "audit.yaml"
CAPTURE_SOURCE = "aihub71447"
QUALITIES = ("양품", "불량품")

Issue = ParseIssue  # scope: doc | image | archive

# 검사 코드 → 심각도(E 오류 · W 경고 · N 정보). 여기 없는 코드는 내지 않는다(시험으로 확인).
CODES = {
    "A01.json_decode": "E", "A01.not_object": "E", "A01.missing_key": "E",
    "A01.missing_meta_key": "W", "A01.encoding_fallback": "W", "A01.image_field": "E",
    "A01.ann_field": "E", "A01.category_id_str": "N", "A01.unknown_field": "N",
    "A02.cat_unknown_id": "E", "A02.cat_duplicate_id": "E", "A02.cat_name_mismatch": "E",
    "A02.cat_name_ws": "W", "A02.cat_incomplete": "W", "A02.ann_unknown_category": "E",
    "A03.image_level_has_polygon": "W", "A03.polygon_class_bbox_only": "W",
    "A03.polygon_class_no_geometry": "E", "A03.rle": "E",
    "A04.orphan_annotation": "E", "A04.orphan_in_doc": "E", "A04.dup_image_id": "E",
    "A04.ambiguous_image_id": "E", "A04.image_no_annotation": "E",
    "A04.dup_annotation_id": "W", "A04.ann_category_undefined": "W",
    "A05.dup_file_name": "E", "A05.cross_split_file_name": "N",
    "A06.label_without_image": "E", "A06.image_without_label": "W",
    "A07.normal_with_defect": "E", "A07.image_level_with_polygon_class": "E",
    "A07.multi_image_level": "W", "A07.quality_mismatch": "W", "A07.multi_class": "N",
    "A08.part_invalid": "W", "A08.quality_invalid": "W", "A08.part_mixed": "W",
    "A08.part_archive_mismatch": "W",
    "A09.poly_odd_length": "W", "A09.poly_too_few_points": "W", "A09.coord_nonfinite": "W",
    "A09.poly_zero_area": "W", "A09.poly_invalid": "W", "A09.poly_closed_duplicate": "N",
    "A09.oob_clipped": "W", "A09.oob": "E", "A09.bbox_nonpositive": "W",
    "A09.bbox_env_mismatch": "W", "A09.area_mismatch": "W", "A09.bbox_missing": "N",
    "A09.area_missing": "N",
    "A11.date_invalid": "W",
    "A12.fname_pattern": "W", "A12.fname_prefix_mismatch": "W", "A12.uuid_dup": "W",
    "A12.archive_class_mismatch": "W",
    "A15.license_ref": "W",
    "A16.archive_unreadable": "E", "A16.archive_name_unparsed": "W", "A16.archive_missing": "W",
    "A16.archive_unexpected": "W", "A16.crc_error": "E", "A16.zero_byte_member": "W",
    "A16.non_json_member": "W",
}
# categories 표에 미등록 ID, 중복 ID, 이름 불일치가 있으면 그 라벨 문서의 이미지를 모두 격리한다. 기준은 data/class_map_v0.yaml이다.
DOC_QUARANTINE_CODES = ("A02.cat_unknown_id", "A02.cat_duplicate_id", "A02.cat_name_mismatch")
PARSE_FAILURE_CODES = ("A01.json_decode", "A01.not_object", "A01.missing_key", "A16.crc_error",
                       "A16.zero_byte_member")


@dataclass(frozen=True)
class AuditConfig:
    bbox_env_tol_px: float = 1.0
    area_rel_tol: float = 0.01
    oob_clip_tol_px: float = 2.0
    min_polygon_points: int = 3
    parse_failure_rate_max: float = 0.001
    class_quarantine_rate_warn: float = 0.05
    same_second_min: int = 3


def load_audit_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AuditConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    known = {f.name for f in fields(AuditConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"audit config: unknown keys {sorted(unknown)}")
    return AuditConfig(**raw)


@dataclass(frozen=True)
class ImageAudit:
    image_key: str
    doc_ref: str
    archive: str
    member: str
    label_member_sha256: str
    official_split: str
    width: int | None
    height: int | None
    license: int | None
    date_captured: str | None
    fname_prefix: str | None
    fname_token2: str | None
    fname_uuid: str | None
    category_ids: tuple[int, ...]
    n_annotations: int
    part: str | None
    quality: str | None
    task_det: int
    task_cls: int
    quarantine: str
    det_boxes: tuple[tuple[float, ...], ...]  # (det_index, x, y, w, h) 원본 픽셀 COCO xywh
    poly_sig: str
    capture_source: str = CAPTURE_SOURCE


IMAGE_COLUMNS = [f.name for f in fields(ImageAudit)]


# 기하 검사


def shoelace(flat: tuple[float, ...]) -> float:
    xs, ys = flat[0::2], flat[1::2]
    n = len(xs)
    return 0.5 * sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))


def _annotation_value(values: set[str | None]) -> str | None:
    present = values - {None}
    if len(present) > 1:
        return "MIXED"
    return next(iter(present), None)


def _clean_polygon(poly: tuple[float, ...], cfg: AuditConfig, codes: list[str]):
    if len(poly) % 2:
        codes.append("A09.poly_odd_length")
        return None
    if not all(math.isfinite(v) for v in poly):
        codes.append("A09.coord_nonfinite")
        return None
    if len(poly) >= 2 * (cfg.min_polygon_points + 1) and poly[:2] == poly[-2:]:
        codes.append("A09.poly_closed_duplicate")
        poly = poly[:-2]
    if len(poly) < 2 * cfg.min_polygon_points:
        codes.append("A09.poly_too_few_points")
        return None
    if shoelace(poly) == 0:
        codes.append("A09.poly_zero_area")
        return None
    return poly


def _oob(xs, ys, w, h, cfg: AuditConfig) -> str | None:
    """None(안쪽) · "clip"(허용오차 안 넘침) · "out"(격리)."""
    if w is None or h is None:
        return None
    tol = cfg.oob_clip_tol_px
    if min(xs) < -tol or min(ys) < -tol or max(xs) > w + tol or max(ys) > h + tol:
        return "out"
    if min(xs) < 0 or min(ys) < 0 or max(xs) > w or max(ys) > h:
        return "clip"
    return None


def _clip_box(x0, y0, x1, y1, w, h):
    if w is not None and h is not None:
        x0, x1 = min(max(x0, 0.0), w), min(max(x1, 0.0), w)
        y0, y1 = min(max(y0, 0.0), h), min(max(y1, 0.0), h)
    return (x0, y0, x1 - x0, y1 - y0)


def check_polygon_annotation(ann: AnnotationRecord, w: int | None, h: int | None,
                             cfg: AuditConfig):
    """다각형 클래스 주석 하나 → (코드 목록, 정본 상자 xywh 또는 None, 유효 다각형 목록).

    정본 상자 = 유효 다각형들의 외접(이미지 경계로 자름). 다각형이 없고 bbox 만 유효하면 bbox.
    """
    codes: list[str] = []
    if ann.seg_form == "rle":
        return ["A03.rle"], None, []
    polys = []
    if ann.seg_form in ("flat", "nested"):
        polys = [p for p in (_clean_polygon(p, cfg, codes) for p in ann.seg_raw) if p is not None]
    elif ann.seg_form == "invalid":
        codes.append("A09.poly_invalid")

    if polys:
        xs = [v for p in polys for v in p[0::2]]
        ys = [v for p in polys for v in p[1::2]]
        env = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        if ann.bbox_form == "ok":
            if any(abs(a - b) > cfg.bbox_env_tol_px for a, b in zip(ann.bbox_raw, env)):
                codes.append("A09.bbox_env_mismatch")
        else:
            codes.append("A09.bbox_missing")
        area_poly = sum(abs(shoelace(p)) for p in polys)
        if ann.area is None:
            codes.append("A09.area_missing")
        elif abs(ann.area - area_poly) / max(area_poly, 1e-9) > cfg.area_rel_tol:
            codes.append("A09.area_mismatch")
        state = _oob(xs, ys, w, h, cfg)
        if state == "out":
            return [*codes, "A09.oob"], None, polys
        if state == "clip":
            codes.append("A09.oob_clipped")
        return codes, _clip_box(min(xs), min(ys), max(xs), max(ys), w, h), polys

    if ann.bbox_form == "ok":
        x, y, bw, bh = ann.bbox_raw
        if bw > 0 and bh > 0:
            state = _oob([x, x + bw], [y, y + bh], w, h, cfg)
            if state == "out":
                return [*codes, "A03.polygon_class_bbox_only", "A09.oob"], None, []
            if state == "clip":
                codes.append("A09.oob_clipped")
            return ([*codes, "A03.polygon_class_bbox_only"],
                    _clip_box(x, y, x + bw, y + bh, w, h), [])
        codes.append("A09.bbox_nonpositive")
    return [*codes, "A03.polygon_class_no_geometry"], None, []


def polygon_signature(polys, w, h) -> str:
    canon = ";".join(sorted(",".join(f"{v:.1f}" for v in p) for p in polys))
    return hashlib.sha256(f"{w}x{h}|{canon}".encode()).hexdigest()[:16]


# 이미지 목록


def list_image_keys(image_archives, *, reject_duplicates=False) -> dict[str, tuple[str, str]]:
    """원천 ZIP 의 central directory 만 읽어 image_key → (archive, member). 바이트는 읽지 않는다."""
    out: dict[str, tuple[str, str]] = {}
    names: set[str] = set()
    for path in sorted(Path(p) for p in image_archives):
        archive = unicodedata.normalize("NFC", path.name)
        with zipfile.ZipFile(path) as zf:
            for e in sorted(list_members(zf), key=lambda e: e.name):
                base = PurePosixPath(e.name).name
                if e.is_dir or not base.lower().endswith((".jpg", ".jpeg")):
                    continue
                if reject_duplicates:
                    if e.name.lstrip("/").startswith("__MACOSX/") or base.startswith("._"):
                        continue
                    folded = base.casefold()
                    if folded in names:
                        raise ValueError(f"Duplicate image basename in source ZIPs: {base}")
                    names.add(folded)
                out.setdefault(base, (archive, e.name))
    return out


# 감사


@dataclass
class AuditResult:
    issues: list[Issue]
    images: list[ImageAudit]
    summary: dict

    def write(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        if out.exists():
            raise FileExistsError(f"{out} exists — audit outputs are never overwritten")
        out.mkdir(parents=True)
        (out / "audit_summary.json").write_text(_dumps(self.summary), encoding="utf-8")
        (out / "audit_summary.md").write_text(render_summary_md(self.summary), encoding="utf-8")
        lines = [json.dumps(asdict(i), ensure_ascii=False, sort_keys=True) for i in self.issues]
        (out / "audit_detail.jsonl").write_text("".join(x + "\n" for x in lines),
                                                encoding="utf-8")
        (out / "audit_images.csv").write_text(images_to_csv(self.images), encoding="utf-8")


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n"


def images_to_csv(images: list[ImageAudit]) -> str:
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(IMAGE_COLUMNS)
    for r in images:
        row = []
        for col in IMAGE_COLUMNS:
            v = getattr(r, col)
            if col == "category_ids":
                v = "|".join(map(str, v))
            elif col == "det_boxes":
                v = json.dumps([list(b) for b in v], separators=(",", ":"))
            row.append("" if v is None else v)
        wr.writerow(row)
    return buf.getvalue()


class _Auditor:
    def __init__(self, cmap: ClassMap, rules: ArchiveRules, cfg: AuditConfig):
        self.cmap, self.rules, self.cfg = cmap, rules, cfg
        self.issues: dict[tuple[str, str, str], Issue] = {}
        self.images: list[ImageAudit] = []
        self.c = defaultdict(Counter)  # 집계 카운터 묶음
        self.doc_quarantine: dict[str, str] = {}
        self.ann_geom: Counter = Counter()

    def add(self, code: str, scope: str, ref: str, detail: str = "") -> None:
        key = (scope, ref, code)
        if key not in self.issues:
            self.issues[key] = Issue(code, CODES[code], scope, ref, detail)

    # ZIP 순회
    def run(self, label_archives, image_keys) -> AuditResult:
        paths = sorted((Path(p) for p in label_archives),
                       key=lambda p: unicodedata.normalize("NFC", p.name))
        names = [unicodedata.normalize("NFC", p.name) for p in paths]
        missing, unexpected, unparsed = inventory_diff(names, self.rules, "label")
        for name in missing:
            self.add("A16.archive_missing", "archive", name)
        for name in unexpected:
            self.add("A16.archive_unexpected", "archive", name)
        for name in unparsed:
            self.add("A16.archive_name_unparsed", "archive", name)
        docs: list[ParsedDoc] = []
        for path in paths:
            arc = parse_archive_name(path.name, self.rules)
            self.c["archives"]["present"] += 1
            self.c["archives"]["nfd_names"] += int(arc.was_nfd)
            try:
                zf = zipfile.ZipFile(path)
            except (zipfile.BadZipFile, OSError):
                self.add("A16.archive_unreadable", "archive", arc.name)
                continue
            with zf:
                for entry in sorted(list_members(zf), key=lambda e: e.name):
                    doc = self.read_member(zf, entry, arc)
                    if doc is not None:
                        docs.append(doc)
        for doc in docs:
            self.audit_doc(doc, parse_archive_name(doc.archive, self.rules))
        self.global_checks(image_keys)
        return self.finish(docs, missing, unexpected, unparsed, image_keys)

    def read_member(self, zf, entry, arc):
        mem = self.c["members"]
        base = PurePosixPath(entry.name).name
        ref = f"{arc.name}::{entry.name}"
        if entry.is_dir:
            mem["dirs"] += 1
            return None
        if entry.name.lstrip("/").startswith("__MACOSX/") or base.startswith("._"):
            mem["macosx_skipped"] += 1
            return None
        mem["leading_slash"] += int(entry.name.startswith("/"))
        self.c["depth"][str(len(PurePosixPath(entry.name.lstrip("/")).parts) - 1)] += 1
        if not base.lower().endswith(".json"):
            mem["non_json"] += 1
            self.add("A16.non_json_member", "doc", ref)
            return None
        mem["json"] += 1
        self.c["name_encoding"][entry.name_encoding] += 1
        if entry.file_size == 0:
            mem["zero_byte"] += 1
            self.add("A16.zero_byte_member", "doc", ref)
            return None
        try:
            data, _ = read_member(zf, entry)
        except MemberReadError:
            mem["crc_error"] += 1
            self.add("A16.crc_error", "doc", ref)
            return None
        return parse_label_doc(data, archive=arc.name, member=entry.name,
                               official_split=arc.official_split)

    # 문서 단위
    def audit_doc(self, doc: ParsedDoc, arc) -> None:
        for i in doc.issues:
            self.add(i.code, i.scope, i.ref, i.detail)
        self.c["json_encoding"][doc.encoding or "undecodable"] += 1
        for path in doc.unknown_fields:
            self.c["unknown_fields"][path] += 1
        if doc.encoding is None or any(i.code in PARSE_FAILURE_CODES for i in doc.issues):
            return
        self.c["images_per_doc"][str(len(doc.images))] += 1

        cmap = self.cmap
        seen: Counter = Counter(c.id for c in doc.categories)
        for cat in doc.categories:
            if cat.id is None or cat.id not in cmap.by_id:
                self.add("A02.cat_unknown_id", "doc", doc.doc_ref, str(cat.id))
                continue
            info = cmap.by_id[cat.id]
            want = (info.name_ko, cmap.supercategory)
            got = (cat.name, cat.supercategory)
            if got == want:
                continue
            if tuple((g or "").strip() for g in got) == want:
                self.add("A02.cat_name_ws", "doc", doc.doc_ref, str(cat.id))
            else:
                self.add("A02.cat_name_mismatch", "doc", doc.doc_ref, str(cat.id))
        if any(n > 1 for n in seen.values()):
            self.add("A02.cat_duplicate_id", "doc", doc.doc_ref)
        doc_cat_ids = set(seen)
        if set(cmap.ids) - doc_cat_ids:
            self.add("A02.cat_incomplete", "doc", doc.doc_ref)
        doc_q = [code for code in DOC_QUARANTINE_CODES if ("doc", doc.doc_ref, code) in self.issues]

        lic_ids = {lic[0] for lic in doc.licenses}
        real_orphans = [a for a in doc.orphan_annotations
                        if a.image_id_local not in doc.ambiguous_image_ids]
        ann_ids = Counter(a.ann_id_local for a in doc.annotations if a.ann_id_local is not None)
        dup_ann_ids = {k for k, n in ann_ids.items() if n > 1}
        by_key = defaultdict(list)
        for a in doc.annotations:
            by_key[a.image_key].append(a)
        for img in doc.images:
            anns = by_key.get(img.image_key, [])
            ambiguous = img.image_id_local in doc.ambiguous_image_ids
            if ambiguous:
                self.add("A04.ambiguous_image_id", "image", img.image_key)
            if real_orphans and len(doc.images) == 1:
                self.add("A04.orphan_in_doc", "image", img.image_key)
            if any(a.ann_id_local in dup_ann_ids for a in anns):
                self.add("A04.dup_annotation_id", "image", img.image_key)
            self.audit_image(doc, img, anns, arc, doc_cat_ids, lic_ids, doc_q, ambiguous)

    # 이미지 단위
    def audit_image(self, doc, img, anns, arc, doc_cat_ids, lic_ids, doc_q, ambiguous):
        cmap, cfg, key = self.cmap, self.cfg, img.image_key
        if not anns and not ambiguous:
            self.add("A04.image_no_annotation", "image", key)
        cats: set[int] = set()
        boxes, valid_polys = [], []
        parts, qualities = set(), set()
        for a in anns:
            self.c["category_id_raw_type"][a.category_id_raw_type] += 1
            parts.add(a.part)
            qualities.add(a.quality)
            if a.part not in self.rules.parts:
                self.add("A08.part_invalid", "image", key, str(a.part))
            if a.quality not in QUALITIES:
                self.add("A08.quality_invalid", "image", key, str(a.quality))
            if a.category_id is None:
                continue
            info = cmap.by_id.get(a.category_id)
            if info is None:
                self.add("A02.ann_unknown_category", "image", key, str(a.category_id))
                continue
            cats.add(a.category_id)
            self.ann_geom[(a.category_id, a.seg_form)] += 1
            if a.category_id not in doc_cat_ids:
                self.add("A04.ann_category_undefined", "image", key, str(a.category_id))
            want_q = "양품" if info.role == "background" else "불량품"
            if a.quality in QUALITIES and a.quality != want_q:
                self.add("A07.quality_mismatch", "image", key)
            if info.role != "detection":
                if a.seg_form in ("flat", "nested", "rle"):
                    self.add("A03.image_level_has_polygon", "image", key)
                continue
            codes, box, polys = check_polygon_annotation(a, img.width, img.height, cfg)
            for code in codes:
                self.add(code, "image", key)
            for p in polys:
                self.c["polygon_orientation"]["neg" if shoelace(p) < 0 else "pos"] += 1
            valid_polys += polys
            if box is not None:
                boxes.append((info.det_index, *(round(v, 4) for v in box)))

        roles = {cmap.by_id[c].role for c in cats}
        if cmap.background_id in cats and len(cats) > 1:
            self.add("A07.normal_with_defect", "image", key)
        if "classification" in roles and "detection" in roles:
            self.add("A07.image_level_with_polygon_class", "image", key)
        n_cls_labels = len(cats & set(cmap.classification_ids))
        if n_cls_labels > 1:
            self.add("A07.multi_image_level", "image", key)
        if len(cats & set(cmap.detection_ids)) > 1:
            self.add("A07.multi_class", "image", key)

        part = _annotation_value(parts)
        if part == "MIXED":
            self.add("A08.part_mixed", "image", key)
        quality = _annotation_value(qualities)
        if arc.parsed and cats:
            if arc.expected_class not in cats:
                self.add("A12.archive_class_mismatch", "image", key)
            if (arc.expected_part is not None and part in self.rules.parts
                    and part != arc.expected_part):
                self.add("A08.part_archive_mismatch", "image", key)
        if img.captured_at is None:
            self.add("A11.date_invalid", "image", key)
        if not img.fname.ok:
            self.add("A12.fname_pattern", "image", key)
        elif cats and int(img.fname.prefix) not in cats:
            self.add("A12.fname_prefix_mismatch", "image", key)
        if img.license is None or img.license not in lic_ids:
            self.add("A15.license_ref", "image", key)

        self.images.append(ImageAudit(
            image_key=key, doc_ref=doc.doc_ref, archive=doc.archive, member=doc.member,
            label_member_sha256=doc.member_sha256, official_split=img.official_split,
            width=img.width, height=img.height, license=img.license,
            date_captured=img.date_captured, fname_prefix=img.fname.prefix,
            fname_token2=img.fname.token2, fname_uuid=img.fname.uuid,
            category_ids=tuple(sorted(cats)), n_annotations=len(anns), part=part,
            quality=quality, task_det=0, task_cls=0, quarantine="|".join(doc_q),
            det_boxes=tuple(sorted(boxes)),
            poly_sig=polygon_signature(valid_polys, img.width, img.height) if valid_polys else "",
        ))

    # 전체 감사 판정
    def global_checks(self, image_keys) -> None:
        occurrences = defaultdict(list)
        for r in self.images:
            occurrences[r.image_key].append(r)
        for key, rows in occurrences.items():
            if len(rows) > 1:
                self.add("A05.dup_file_name", "image", key, str(len(rows)))
                if len({r.official_split for r in rows}) > 1:
                    self.add("A05.cross_split_file_name", "image", key)
        by_uuid = defaultdict(set)
        for r in self.images:
            if r.fname_uuid:
                by_uuid[r.fname_uuid].add(r.image_key)
        for keys in by_uuid.values():
            if len(keys) > 1:
                for k in keys:
                    self.add("A12.uuid_dup", "image", k)
        if image_keys is not None:
            labelled = set(occurrences)
            for key in sorted(labelled - set(image_keys)):
                self.add("A06.label_without_image", "image", key)
            for key in sorted(set(image_keys) - labelled):
                self.add("A06.image_without_label", "image", key)

    def decide(self) -> None:
        reasons = defaultdict(set)
        for (scope, ref, code), issue in self.issues.items():
            if scope == "image" and issue.severity == "E":
                reasons[ref].add(code)
        cmap = self.cmap
        decided = []
        for r in self.images:
            why = set(filter(None, r.quarantine.split("|"))) | reasons.get(r.image_key, set())
            det = cls = 0
            if not why:
                roles = {cmap.by_id[c].role for c in r.category_ids}
                if roles == {"background"} or roles == {"detection"}:
                    det = cls = 1
                elif roles == {"classification"}:
                    cls = int(len(r.category_ids) == 1)
            decided.append(ImageAudit(**{**asdict(r), "category_ids": r.category_ids,
                                         "det_boxes": r.det_boxes if det else (),
                                         "task_det": det, "task_cls": cls,
                                         "quarantine": "|".join(sorted(why))}))
        self.images = sorted(decided, key=lambda r: (r.image_key, r.doc_ref))

    def finish(self, docs, missing, unexpected, unparsed, image_keys) -> AuditResult:
        self.decide()
        issues = sorted(self.issues.values(), key=lambda i: (i.scope, i.ref, i.code))
        return AuditResult(issues, self.images,
                           self.summarize(issues, missing, unexpected, unparsed, image_keys))

    def summarize(self, issues, missing, unexpected, unparsed, image_keys) -> dict:
        cmap, cfg, imgs = self.cmap, self.cfg, self.images
        n_json = self.c["members"]["json"]
        failed = len({i.ref for i in issues if i.code in PARSE_FAILURE_CODES})
        by_class, class_split, class_part = Counter(), defaultdict(Counter), defaultdict(Counter)
        q_by_class = defaultdict(Counter)
        for r in imgs:
            for c in r.category_ids or ("none",):
                by_class[str(c)] += 1
                class_split[str(c)][r.official_split] += 1
                class_part[str(c)][str(r.part)] += 1
                q_by_class[str(c)]["images"] += 1
                q_by_class[str(c)]["quarantined"] += int(bool(r.quarantine))
        q_rates = {c: {"images": v["images"], "quarantined": v["quarantined"],
                       "rate": round(v["quarantined"] / v["images"], 6)}
                   for c, v in sorted(q_by_class.items())}
        over = sorted(c for c, v in q_rates.items() if v["rate"] > cfg.class_quarantine_rate_warn)
        by_reason = Counter(code for r in imgs for code in filter(None, r.quarantine.split("|")))
        valid_dates = [r.date_captured for r in imgs if ("image", r.image_key, "A11.date_invalid")
                       not in self.issues and r.date_captured]
        dates = sorted(d[:10] for d in valid_dates)
        same_second = sum(1 for n in Counter(valid_dates).values() if n >= cfg.same_second_min)
        tok = Counter(r.fname_token2 for r in imgs if r.fname_token2 is not None)
        tok_part = {(r.fname_token2, r.part) for r in imgs if r.fname_token2 is not None}
        cooc = Counter("+".join(map(str, r.category_ids)) for r in imgs if len(r.category_ids) > 1)
        geom = defaultdict(Counter)
        for (cid, form), n in self.ann_geom.items():
            geom[str(cid)][form] += n
        return {
            "audit_version": AUDIT_VERSION,
            "class_map_version": cmap.version,
            "class_map_digest": cmap.digest(),
            "archive_naming_version": self.rules.naming_version,
            "config": asdict(cfg),
            "archives": {"present": self.c["archives"]["present"],
                         "nfd_names": self.c["archives"]["nfd_names"],
                         "missing": missing, "unexpected": unexpected, "unparsed": unparsed,
                         "unreadable": sum(1 for i in issues
                                           if i.code == "A16.archive_unreadable")},
            "members": {k: self.c["members"][k] for k in
                        ("json", "non_json", "dirs", "macosx_skipped", "zero_byte", "crc_error",
                         "leading_slash")}
            | {"name_encoding": dict(sorted(self.c["name_encoding"].items())),
               "depth": dict(sorted(self.c["depth"].items(), key=lambda kv: int(kv[0])))},
            "docs": {"failed": failed, "parsed": n_json - failed,
                     "images_per_doc": dict(sorted(self.c["images_per_doc"].items(),
                                                   key=lambda kv: int(kv[0]))),
                     "json_encoding": dict(sorted(self.c["json_encoding"].items())),
                     "unknown_fields": dict(sorted(self.c["unknown_fields"].items()))},
            "parse_failure_rate": round(failed / n_json, 6) if n_json else 0.0,
            "images": {"records": len(imgs), "unique_keys": len({r.image_key for r in imgs}),
                       "by_class": dict(sorted(by_class.items())),
                       "by_class_split": {c: dict(sorted(v.items()))
                                          for c, v in sorted(class_split.items())},
                       "by_class_part": {c: dict(sorted(v.items()))
                                         for c, v in sorted(class_part.items())},
                       "declared_size": dict(sorted(Counter(f"{r.width}x{r.height}"
                                                            for r in imgs).items())),
                       "annotations_per_image": _hist(r.n_annotations for r in imgs),
                       "classes_per_image": _hist(len(r.category_ids) for r in imgs),
                       "cooccurrence": dict(sorted(cooc.items()))},
            "annotations": {"category_id_raw_type":
                            dict(sorted(self.c["category_id_raw_type"].items())),
                            "geom_kind_by_class": {c: dict(sorted(v.items()))
                                                   for c, v in sorted(geom.items())},
                            "polygon_orientation":
                            dict(sorted(self.c["polygon_orientation"].items()))},
            "dates": {"min_day": dates[0] if dates else None,
                      "max_day": dates[-1] if dates else None,
                      "invalid": sum(1 for i in issues if i.code == "A11.date_invalid"),
                      "by_hour": _hist(int(d[11:13]) for d in valid_dates),
                      "same_second_clusters": same_second},
            "filenames": {"pattern_ok": sum(1 for r in imgs if r.fname_prefix is not None),
                          "token2_distinct": len(tok),
                          "images_per_token2": ({"min": min(tok.values()),
                                                 "median": statistics.median(tok.values()),
                                                 "max": max(tok.values())} if tok else {}),
                          "token2_part_cells": len(tok_part),
                          "extension": dict(sorted(Counter(
                              PurePosixPath(r.image_key).suffix for r in imgs).items()))},
            "issues": {code: {"severity": CODES[code], "count": n}
                       for code, n in sorted(Counter(i.code for i in issues).items())},
            "quarantine": {"total": sum(1 for r in imgs if r.quarantine),
                           "by_reason": dict(sorted(by_reason.items())),
                           "by_class": q_rates, "classes_over_warn_rate": over},
            "tasks": {"det_eligible_by_class": _by_class(imgs, "task_det"),
                      "cls_eligible_by_class": _by_class(imgs, "task_cls")},
            "a06_image_label": "unverified" if image_keys is None else "checked",
        }


def _hist(values) -> dict[str, int]:
    return {str(k): v for k, v in sorted(Counter(values).items())}


def _by_class(imgs, attr) -> dict[str, int]:
    out = Counter()
    for r in imgs:
        if getattr(r, attr):
            for c in r.category_ids:
                out[str(c)] += 1
    return dict(sorted(out.items()))


def render_summary_md(s: dict) -> str:
    lines = [f"# 감사 요약 ({s['audit_version']})", "",
             f"- class_map_version `{s['class_map_version']}` digest `{s['class_map_digest']}`",
             (f"- ZIP: 있음 {s['archives']['present']}, 빠짐 {len(s['archives']['missing'])}, "
              f"기대 밖 {len(s['archives']['unexpected'])}, 이름 해석 불가 "
              f"{len(s['archives']['unparsed'])}, 열기 실패 {s['archives']['unreadable']}"),
             f"- JSON 멤버 {s['members']['json']}, 파싱 실패율 {s['parse_failure_rate']}",
             (f"- 이미지 레코드 {s['images']['records']}, 고유 키 {s['images']['unique_keys']}, "
              f"격리 {s['quarantine']['total']}, A06 {s['a06_image_label']}"), "",
             "| 검사 코드 | 심각도 | 건수 |", "|---|---|---|"]
    lines += [f"| {c} | {v['severity']} | {v['count']} |" for c, v in s["issues"].items()]
    lines += ["", "| 클래스 | 이미지 | 격리 | 격리율 |", "|---|---|---|---|"]
    lines += [f"| {c} | {v['images']} | {v['quarantined']} | {v['rate']} |"
              for c, v in s["quarantine"]["by_class"].items()]
    return "\n".join(lines) + "\n"


def run_label_audit(label_archives, *, cmap: ClassMap | None = None,
                    rules: ArchiveRules | None = None, config: AuditConfig | None = None,
                    image_keys=None) -> AuditResult:
    """라벨 ZIP을 감사한다. image_keys를 주면 이미지나 라벨 한쪽이 빠진 항목(A06)도 찾는다."""
    return _Auditor(cmap or load_class_map(), rules or load_archive_rules(),
                    config or load_audit_config()).run(label_archives, image_keys)


_OPTIONAL_STR = ("date_captured", "fname_prefix", "fname_token2", "fname_uuid", "part", "quality")
_OPTIONAL_INT = ("width", "height", "license")


def read_images_csv(path: str | Path) -> list[ImageAudit]:
    """audit_images.csv → ImageAudit 목록(images_to_csv 의 역). Colab · Mac 에서 감사와 분할을 나눠 돌릴 때."""
    out = []
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            v: dict = dict(row)
            for k in _OPTIONAL_STR:
                v[k] = v[k] or None
            for k in _OPTIONAL_INT:
                v[k] = int(v[k]) if v[k] else None
            v["category_ids"] = tuple(int(c) for c in v["category_ids"].split("|") if c)
            v["n_annotations"] = int(v["n_annotations"])
            v["task_det"], v["task_cls"] = int(v["task_det"]), int(v["task_cls"])
            v["det_boxes"] = tuple(tuple(b) for b in json.loads(v["det_boxes"]))
            out.append(ImageAudit(**v))
    return out

"""1024c: 승인된 라벨 ZIP(이 Mac 의 Drive 마운트)으로 라벨 단계 감사를 돌리는 CLI.

  python -m data.run_label_audit probe --out ~/nova508_data/audit/<YYYYMMDD>-v<n>-probe
  python -m data.run_label_audit audit --out ~/nova508_data/audit/<YYYYMMDD>-v<n>

probe 는 가장 작은 VL ZIP 하나의 내부 구조(멤버 배치 · 인코딩 · 문서 꼴 · 필드)를 파일명 없이 요약하고
그 ZIP 만 감사한다. audit 는 승인 폴더의 라벨 ZIP 전부를 감사한다. 산출물은 모두 ~/nova508_data/audit/
아래 새 폴더(미추적)에 쓴다. 저장소에는 집계만 옮긴다(파일명 · 경로 · 좌표 0). 이미지 ZIP 은 열지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import unicodedata
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath

from data.archives import load_archive_rules, parse_archive_name
from data.audit import run_label_audit
from data.paths import (
    LOCAL_LABEL_APPROVAL,
    NOVA_DATA_CAP,
    NOVA_DATA_ROOT,
    RealDataAccessDenied,
    approved_label_archives,
    check_audit_output_dir,
    dir_size,
    load_label_approval,
)
from data.schema import classify_bbox, classify_segmentation, parse_filename
from data.zipio import list_members, read_member


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


SF_DATALESS = 0x40000000  # macOS: 내용이 아직 로컬에 없는 File Provider(온라인 전용) 파일


def is_dataless(path: Path) -> bool:
    return bool(getattr(path.stat(), "st_flags", 0) & SF_DATALESS)


def _has_json(path: Path) -> bool:
    with zipfile.ZipFile(path) as zf:
        return any(i.filename.lower().endswith(".json") for i in zf.infolist())


def probe_archive(path: Path) -> dict:
    """ZIP 하나의 구조 요약. 파일명 · 폴더명 · 좌표는 넣지 않는다(일치 여부 · 분포만)."""
    arc = parse_archive_name(path.name, load_archive_rules())
    stem = arc.name[:-4]
    mem = Counter(dict.fromkeys(("dirs", "json", "non_json", "nfd_names", "undecodable",
                                 "leading_slash"), 0))
    enc, depth = Counter(), Counter()
    tops, keys = set(), {k: Counter() for k in ("top", "image", "annotation", "attributes",
                                                 "category")}
    per_doc, cid_types, seg_forms, bbox_forms, json_enc = (Counter() for _ in range(5))
    stem_match = stem_total = fname_ok = n_images = 0
    licenses, versions = Counter(), Counter()
    with zipfile.ZipFile(path) as zf:
        for e in list_members(zf):
            if e.is_dir:
                mem["dirs"] += 1
                continue
            base = PurePosixPath(e.name).name
            mem["leading_slash"] += int(e.name.startswith("/"))
            parts = PurePosixPath(e.name.lstrip("/")).parts
            depth[str(len(parts) - 1)] += 1
            enc[e.name_encoding] += 1
            mem["nfd_names"] += int(e.was_nfd)
            if len(parts) > 1:
                tops.add(parts[0])
            if not base.lower().endswith(".json"):
                mem["non_json"] += 1
                continue
            mem["json"] += 1
            data, _ = read_member(zf, e)
            # BOM 은 명시적으로 본다(utf-8-sig 는 BOM 없는 UTF-8 도 읽으므로 순서로 가리면 틀린다).
            codecs = ("utf-8-sig",) if data.startswith(b"\xef\xbb\xbf") else ("utf-8", "cp949")
            for codec in codecs:
                try:
                    doc = json.loads(data.decode(codec))
                    json_enc[codec] += 1
                    break
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
            else:
                mem["undecodable"] += 1
                continue
            keys["top"].update(doc.keys())
            imgs = doc.get("images") or []
            per_doc[str(len(imgs))] += 1
            versions[str((doc.get("info") or {}).get("version"))] += 1
            for lic in doc.get("licenses") or []:
                licenses[f"{lic.get('name')} | {lic.get('url')}"] += 1
            for c in doc.get("categories") or []:
                keys["category"].update(c.keys())
            for img in imgs:
                n_images += 1
                keys["image"].update(img.keys())
                fname = unicodedata.normalize("NFC", str(img.get("file_name", "")))
                fname_ok += int(parse_filename(fname).ok)
                if len(imgs) == 1:
                    stem_total += 1
                    stem_match += int(base.rsplit(".", 1)[0] == fname.rsplit(".", 1)[0])
            for a in doc.get("annotations") or []:
                keys["annotation"].update(a.keys())
                keys["attributes"].update((a.get("attributes") or {}).keys())
                cid = a.get("category_id")
                cid_types[type(cid).__name__] += 1
                seg_forms[classify_segmentation(a.get("segmentation"))[0]] += 1
                bbox_forms[classify_bbox(a.get("bbox"))[0]] += 1
    return {
        "archive_kind": arc.kind, "archive_parsed": arc.parsed, "archive_name_nfd": arc.was_nfd,
        "bytes": path.stat().st_size, "members": dict(sorted(mem.items())),
        "member_name_encoding": dict(sorted(enc.items())),
        "member_depth": dict(sorted(depth.items())),
        "structure": {
            "top_folders": len(tops),
            "top_folder_equals_archive_stem": (unicodedata.normalize("NFC", next(iter(tops)))
                                               == stem) if len(tops) == 1 else None,
            "images_per_doc": dict(sorted(per_doc.items(), key=lambda kv: int(kv[0]))),
            "member_stem_equals_file_name_stem": round(stem_match / stem_total, 6)
            if stem_total else None,
            "file_name_pattern_ok": round(fname_ok / n_images, 6) if n_images else None,
        },
        "json_encoding": dict(sorted(json_enc.items())),
        "keys": {k: dict(sorted(v.items())) for k, v in keys.items()},
        "category_id_types": dict(sorted(cid_types.items())),
        "segmentation_forms": dict(sorted(seg_forms.items())),
        "bbox_forms": dict(sorted(bbox_forms.items())),
        "info_version": dict(sorted(versions.items())),
        "licenses": dict(sorted(licenses.items())),
    }


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n",
                    encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="승인된 라벨 ZIP 라벨 단계 감사(1024c)")
    ap.add_argument("command", choices=("probe", "audit"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=LOCAL_LABEL_APPROVAL)
    ap.add_argument("--data-root", type=Path, default=NOVA_DATA_ROOT)
    args = ap.parse_args(argv)
    appr = load_label_approval(args.config)
    skipped: list[str] = []
    try:
        archives = approved_label_archives(appr, skipped)
        out = check_audit_output_dir(args.out, data_root=args.data_root)
    except (RealDataAccessDenied, FileExistsError) as exc:
        print(f"거부: {exc}", file=sys.stderr)
        return 2
    # 온라인 전용 파일은 읽기를 시도하지 않는다(이 실행 환경에서는 EDEADLK 로 실패한다). Drive 에서
    # 오프라인 사용으로 내려받은 뒤에 다시 돌린다. 아무것도 쓰지 않고 멈춘다.
    dataless = [p for p in archives if is_dataless(p)]
    if dataless:
        print(f"거부: 라벨 ZIP {len(dataless)}/{len(archives)} 개가 온라인 전용(dataless)이다 — "
              "Drive 에서 오프라인 사용으로 내려받은 뒤 다시 실행", file=sys.stderr)
        return 4
    started = datetime.now().isoformat(timespec="seconds")
    targets = archives
    if args.command == "probe":
        vl = [p for p in archives if parse_archive_name(p.name, load_archive_rules()).prefix == "VL"
              and _has_json(p)]
        if not vl:
            print("거부: JSON 멤버가 있는 VL ZIP 이 없다", file=sys.stderr)
            return 2
        targets = [min(vl, key=lambda p: p.stat().st_size)]
    res = run_label_audit(targets)
    res.write(out)
    if args.command == "probe":
        _write_json(out / "probe_summary.json", probe_archive(targets[0]))
    with open(out / "archives.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["archive", "bytes", "sha256", "zip_entries"])
        for p in targets:
            with zipfile.ZipFile(p) as zf:
                n = len(zf.infolist())
            wr.writerow([unicodedata.normalize("NFC", p.name), p.stat().st_size,
                         _file_sha256(p), n])
    total = dir_size(Path(args.data_root).expanduser())
    _write_json(out / "run.json", {
        "command": args.command, "approval_ref": appr.ref, "archives": len(targets),
        "skipped_non_label": skipped, "started_at": started,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "data_root_bytes_after": total, "data_root_cap": NOVA_DATA_CAP,
    })
    s = res.summary
    print(f"{args.command}: ZIP {len(targets)}, JSON {s['members']['json']}, 이미지 "
          f"{s['images']['records']}, 격리 {s['quarantine']['total']}, 문제 코드 "
          f"{len(s['issues'])} → {out}")
    if total > NOVA_DATA_CAP:
        print(f"경고: {args.data_root} 합계 {total} B 가 상한을 넘었다", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

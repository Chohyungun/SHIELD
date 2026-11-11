"""AI Hub 원천 ZIP 검증 — 다운로드 tar(.zip.partN 조각) → 결합 ZIP 의 CRC · 라벨 1:1 · sha256.

검토 책임자 답(A 06): VS 스크래치 원천(Validation, VS_도막 손상_스크래치.zip)을 사용자가 Mac 에서 받는다. 이
모듈은 정상 엔진커버 검증 절차를 데이터 도구에 구현한다(조각 결합 → ZIP CRC → 멤버와 VL 라벨
1:1 → sha256). AI Hub 응답 tar 의 조각 규칙은 grunt cloud_transfer.source_chunks 와 같다: 멤버 이름
`<…>/<이름>.zip.part<N>`, 첫 조각 N = 0, 둘째 조각부터 N 이 순번(1, 2, …)이거나 바이트 오프셋이다.

검증은 결합 ZIP 을 디스크에 만들지 않는다 — tar 안의 조각을 이어 붙인 가상 파일 위에서 zipfile 을 연다
(Mac 용량 상한). 결합 파일은 --join-to 로만 새 파일에 쓰고(덮어쓰기 0), 다시 읽어 sha256 을 대조한다.
Drive 로의 결합(업로드)은 사용자 승인 뒤에만 한다.

경로 정규화(v2, 검토 책임자 답 이전 검토): AI Hub ZIP 은 멤버 이름이 `/302_19_<uuid>.jpg` 처럼 선행 `/` 하나로
시작한다(라벨 ZIP 도 같다). 선행 `/` 하나를 떼고 남은 이름이 상대경로이고 `..` · 드라이브 문자(`C:`) ·
빈 이름이 없으면 안전으로 본다. 판정은 PASS 그대로 두고 `verdict_detail` = "PASS(경로 정규화)" 와
`path_normalization`(규칙 · 원래 이름 꼴 · 라벨 ZIP 과 같은 꼴인지)을 남긴다. 그 밖의 FAIL 항목은 그대로다.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath

from data.zipio import MemberReadError, iter_member_chunks, list_members

VERSION = "a-vs-source-verify-v2"
NORMALIZE_RULE = "strip-one-leading-slash; then relative, no '..', no drive letter, non-empty"
DRIVE_RE = re.compile(r"[A-Za-z]:")
PART_RE = re.compile(r"(.+\.zip)\.part(\d+)")
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
CHUNK = 8 << 20


class SourceError(Exception):
    """tar 조각 구성이 규칙과 다르다(검증 FAIL 이 아니라 입력 거부)."""


def stem(name: str) -> str:
    base = unicodedata.normalize("NFC", name.replace("\\", "/").rsplit("/", 1)[-1])
    return base.rsplit(".", 1)[0].casefold()


def normalize_member(name: str) -> tuple[str | None, bool]:
    """(정규화 이름 | 안전하지 않으면 None, 선행 / 를 뗐는지)."""
    raw = name.replace("\\", "/")
    stripped = raw.startswith("/") and not raw.startswith("//")
    norm = raw[1:] if stripped else raw
    p = PurePosixPath(norm)
    if (not norm or p.is_absolute() or ".." in p.parts
            or (p.parts and DRIVE_RE.fullmatch(p.parts[0]))):
        return None, stripped
    return norm, stripped


def name_form(names) -> dict:
    names = list(names)
    lead = sum(n.startswith("/") for n in names)
    return {"leading_slash": lead, "relative": len(names) - lead}


def tar_segments(tar_path: str | Path, expected_zip: str) -> list[tuple[int, int]]:
    """tar 의 조각 멤버 → [(파일 안 데이터 오프셋, 크기)]. 이름 · 순서가 규칙과 다르면 SourceError."""
    want = unicodedata.normalize("NFC", expected_zip).replace(" ", "_")
    segs, mode, offset = [], None, 0
    with tarfile.open(tar_path, mode="r:") as tf:
        for i, m in enumerate(m for m in tf if not m.isdir()):
            match = PART_RE.fullmatch(m.name)
            if not m.isfile() or not match:
                raise SourceError(f"unexpected tar member {m.name!r}")
            if unicodedata.normalize("NFC", match[1].rsplit("/", 1)[-1]).replace(" ", "_") != want:
                raise SourceError(f"tar member {m.name!r} is not {expected_zip}")
            n = int(match[2])
            if i == 1:
                mode = "ordinal" if n == 1 else "offset"
            if n != (i if mode == "ordinal" else offset):
                raise SourceError(f"part {n} out of order at member {i}")
            segs.append((m.offset_data, m.size))
            offset += m.size
    if not segs:
        raise SourceError("no .zip.part members in tar")
    return segs


def source_segments(path: str | Path, expected_zip: str) -> list[tuple[int, int]]:
    """tar 면 조각 목록, 이미 결합된 ZIP 이면 파일 전체 한 조각."""
    p = Path(path)
    if tarfile.is_tarfile(p):
        return tar_segments(p, expected_zip)
    if not zipfile.is_zipfile(p):
        raise SourceError(f"{p.name} is neither a tar nor a zip")
    return [(0, p.stat().st_size)]


class SegmentReader(io.RawIOBase):
    """한 파일 안의 여러 구간을 이어 붙인 읽기 전용 · seek 가능 파일."""

    def __init__(self, path: str | Path, segments):
        self._fh = open(path, "rb")  # noqa: SIM115 — close() 에서 닫는다
        self._segs, self._starts, total = list(segments), [], 0
        for _, size in self._segs:
            self._starts.append(total)
            total += size
        self._size, self._pos = total, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, pos, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + pos)
        return self._pos

    def readinto(self, b):
        want, done = len(b), 0
        while done < want and self._pos < self._size:
            i = max(j for j, s in enumerate(self._starts) if s <= self._pos)
            off, size = self._segs[i]
            inner = self._pos - self._starts[i]
            n = min(want - done, size - inner)
            self._fh.seek(off + inner)
            chunk = self._fh.read(n)
            if len(chunk) != n:
                raise OSError("source file truncated")
            b[done:done + n] = chunk
            done += n
            self._pos += n
        return done

    def close(self):
        self._fh.close()
        super().close()


def _stream_sha(reader: SegmentReader, sink=None) -> str:
    h = hashlib.sha256()
    reader.seek(0)
    while chunk := reader.read(CHUNK):
        h.update(chunk)
        if sink is not None:
            sink.write(chunk)
    return h.hexdigest()


def verify_source(source: str | Path, label_zip: str | Path, expected_zip: str, *,
                  join_to: str | Path | None = None) -> dict:
    """PASS = 모든 멤버 CRC 정상 · 이미지 확장자 · 안전한 경로 · basename 중복 0 · 라벨 stem 과 1:1."""
    source, label_zip = Path(source), Path(label_zip)
    segs = source_segments(source, expected_zip)
    rep = {"version": VERSION, "expected_zip": unicodedata.normalize("NFC", expected_zip),
           "source_file": unicodedata.normalize("NFC", source.name),
           "source_bytes": source.stat().st_size, "parts": len(segs),
           "zip_bytes": sum(s for _, s in segs)}
    with zipfile.ZipFile(label_zip) as lz:
        label_names = [e.name for e in list_members(lz) if not e.is_dir and e.name.endswith(".json")]
        labels = {stem(n) for n in label_names}
    reader = SegmentReader(source, segs)
    try:
        with zipfile.ZipFile(reader) as zf:
            entries = [e for e in list_members(zf) if not e.is_dir]
            crc_bad, unsafe, not_image, seen, dup, stripped = [], [], [], {}, [], 0
            for e in entries:
                p = PurePosixPath(e.name.replace("\\", "/"))
                norm, lead = normalize_member(e.name)
                stripped += lead and norm is not None
                if norm is None:
                    unsafe.append(e.name)
                if p.suffix.lower() not in IMAGE_EXT:
                    not_image.append(e.name)
                if stem(e.name) in seen:
                    dup.append(e.name)
                seen[stem(e.name)] = e.name
                try:
                    for _ in iter_member_chunks(zf, e, CHUNK):
                        pass
                except MemberReadError:
                    crc_bad.append(e.name)
        rep["zip_sha256"] = _stream_sha(reader)
        images = set(seen)
        rep.update(members=len(entries), crc_errors=len(crc_bad), unsafe_paths=len(unsafe),
                   not_image=len(not_image), duplicate_basenames=len(dup),
                   label_archive=unicodedata.normalize("NFC", label_zip.name), labels=len(labels),
                   zip_only=len(images - labels), label_only=len(labels - images),
                   examples={k: sorted(v)[:5] for k, v in
                             {"crc_errors": crc_bad, "unsafe_paths": unsafe, "not_image": not_image,
                              "duplicate_basenames": dup, "zip_only": images - labels,
                              "label_only": labels - images}.items() if v})
        ok = (entries and not (crc_bad or unsafe or not_image or dup)
              and images == labels)
        rep["verdict"] = "PASS" if ok else "FAIL"
        mform, lform = name_form(e.name for e in entries), name_form(label_names)
        rep["path_normalization"] = {
            "rule": NORMALIZE_RULE, "normalized_members": stripped,
            "member_name_form": mform, "label_name_form": lform,
            "same_form_as_label": (mform["leading_slash"] == 0) == (lform["leading_slash"] == 0)
            and (mform["relative"] == 0) == (lform["relative"] == 0)}
        rep["verdict_detail"] = ("PASS(경로 정규화)" if ok and stripped else rep["verdict"])
        if join_to is not None:
            if rep["verdict"] != "PASS":
                raise SourceError("refusing to join a source that did not PASS")
            out = Path(join_to)
            with open(out, "xb") as fh:  # 새 파일만
                written = _stream_sha(reader, fh)
            h = hashlib.sha256()
            with open(out, "rb") as fh:
                while chunk := fh.read(CHUNK):
                    h.update(chunk)
            if written != rep["zip_sha256"] or h.hexdigest() != rep["zip_sha256"]:
                raise SourceError(f"joined {out.name} sha256 readback differs")
            rep["joined"] = {"file": unicodedata.normalize("NFC", out.name),
                             "bytes": out.stat().st_size, "sha256": h.hexdigest()}
    finally:
        reader.close()
    return rep


def source_listing(source: str | Path, expected_zip: str) -> dict:
    """원천(tar 또는 결합 ZIP)의 중앙 목록 → {basename casefold: (ZIP 이름, 멤버, crc32)}. 바이트는 읽지 않는다.
    data.e01_subset.normal_listing 과 같은 꼴(증분 묶음 입력)."""
    name = unicodedata.normalize("NFC", expected_zip)
    reader = SegmentReader(source, source_segments(source, expected_zip))
    out = {}
    try:
        with zipfile.ZipFile(reader) as zf:
            for i in zf.infolist():
                if i.is_dir():
                    continue
                k = unicodedata.normalize("NFC", i.filename.rsplit("/", 1)[-1]).casefold()
                if k in out:
                    raise SourceError(f"member listed twice: {i.filename}")
                out[k] = (name, i.filename, f"{i.CRC:08x}")
    finally:
        reader.close()
    return out


def main(argv=None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="AI Hub 원천 tar/ZIP 검증(조각 결합 · CRC · 라벨 1:1 · sha256)")
    ap.add_argument("--source", required=True, type=Path, help="받은 .tar(또는 결합된 .zip)")
    ap.add_argument("--label-zip", required=True, type=Path, help="짝 라벨 ZIP(VL_…) — 중앙 목록만 읽는다")
    ap.add_argument("--name", required=True, help="원천 ZIP 이름, 예: 'VS_도막 손상_스크래치.zip'")
    ap.add_argument("--report", type=Path, help="보고 JSON(새 파일만)")
    ap.add_argument("--join-to", type=Path, help="PASS 일 때만 결합 ZIP 을 이 새 파일로 쓴다")
    args = ap.parse_args(argv)
    for p in (args.report, args.join_to):
        if p is not None and p.exists():
            print(f"거부: {p} exists — never overwritten", file=sys.stderr)
            return 2
    try:
        rep = verify_source(args.source, args.label_zip, args.name, join_to=args.join_to)
    except (SourceError, FileExistsError, zipfile.BadZipFile) as exc:
        print(f"거부: {exc}", file=sys.stderr)
        return 2
    body = json.dumps(rep, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    if args.report:
        with open(args.report, "x", encoding="utf-8") as fh:
            fh.write(body)
    print(body, end="")
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""ZIP 멤버 단위 읽기 — 전체 해제 없이 central directory 와 멤버 스트림만 쓴다.

멤버 이름: ZIP 범용 플래그 bit 11(UTF-8)이 없으면 zipfile 은 cp437 로 디코드한다. 그 바이트를
UTF-8 → cp949 순으로 다시 해석하고, 둘 다 안 되면 cp437 결과를 그대로 둔다. 최종 이름은 NFC.
"""

from __future__ import annotations

import hashlib
import unicodedata
import zipfile
import zlib
from collections.abc import Iterator
from dataclasses import dataclass

UTF8_FLAG = 0x800
DEFAULT_CHUNK = 1 << 20


class MemberReadError(Exception):
    """멤버를 끝까지 읽지 못했거나 CRC 가 맞지 않는다."""


@dataclass(frozen=True)
class MemberEntry:
    name: str
    raw_name: str
    name_encoding: str  # utf8-flag | ascii | utf8-noflag | cp949 | cp437
    was_nfd: bool
    is_dir: bool
    file_size: int
    compress_size: int
    crc: int
    info: zipfile.ZipInfo


def decode_member_name(info: zipfile.ZipInfo) -> tuple[str, str]:
    if info.flag_bits & UTF8_FLAG:
        return info.filename, "utf8-flag"
    try:
        raw = info.filename.encode("cp437")
    except UnicodeEncodeError:
        return info.filename, "cp437"
    if raw.isascii():
        return info.filename, "ascii"
    for enc, label in (("utf-8", "utf8-noflag"), ("cp949", "cp949")):
        try:
            return raw.decode(enc), label
        except UnicodeDecodeError:
            continue
    return info.filename, "cp437"


def list_members(zf: zipfile.ZipFile) -> list[MemberEntry]:
    out = []
    for info in zf.infolist():
        decoded, encoding = decode_member_name(info)
        name = unicodedata.normalize("NFC", decoded)
        out.append(
            MemberEntry(
                name=name,
                raw_name=info.filename,
                name_encoding=encoding,
                was_nfd=(decoded != name),
                is_dir=info.is_dir(),
                file_size=info.file_size,
                compress_size=info.compress_size,
                crc=info.CRC,
                info=info,
            )
        )
    return out


def iter_member_chunks(zf: zipfile.ZipFile, entry: MemberEntry,
                       chunk_size: int = DEFAULT_CHUNK) -> Iterator[bytes]:
    """멤버를 chunk 단위로 흘려 보낸다. 끝까지 읽으면 zipfile 이 CRC 를 검사한다."""
    try:
        with zf.open(entry.info) as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    return
                yield chunk
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError) as exc:
        raise MemberReadError(f"{entry.name}: {exc}") from exc


def read_member(zf: zipfile.ZipFile, entry: MemberEntry,
                chunk_size: int = DEFAULT_CHUNK) -> tuple[bytes, str]:
    """멤버 바이트와 sha256(hex). 라벨 JSON 같은 작은 멤버용."""
    h = hashlib.sha256()
    parts = []
    for chunk in iter_member_chunks(zf, entry, chunk_size):
        h.update(chunk)
        parts.append(chunk)
    return b"".join(parts), h.hexdigest()

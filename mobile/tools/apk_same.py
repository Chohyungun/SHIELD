"""Compare two independently signed APK builds, ignoring only AGP dependency value bytes."""

import argparse
import mmap
import struct
import sys
from pathlib import Path

DEPENDENCY = 0x504B4453
SIGNATURES = {0x7109871A, 0xF05368C0, 0x1B93AD61}
MAGIC = b"APK Sig Block 42"
CHUNK = 1024 * 1024


def directory(data):
    # A comment can contain the EOCD signature. Accept only one matching directory.
    first = max(0, len(data) - 65535 - 22)
    candidates = []
    for_search = first
    while (end := data.find(b"PK\x05\x06", for_search)) >= 0:
        for_search = end + 4
        if end + 22 > len(data):
            continue
        disk, cd_disk, count, total, size, offset, comment = struct.unpack_from(
            "<4H2IH", data, end + 4
        )
        if (
            disk
            or cd_disk
            or count != total
            or not 0 < total < 65535
            or end + 22 + comment != len(data)
            or offset + size != end
            or offset < 32
        ):
            continue
        pos = offset
        for _ in range(total):
            if pos + 46 > end or data[pos : pos + 4] != b"PK\x01\x02":
                break
            pos += 46 + sum(struct.unpack_from("<3H", data, pos + 28))
        else:
            if pos == end:
                candidates.append((offset, total))
    if len(candidates) != 1:
        raise ValueError("expected one classic single-disk ZIP directory")
    return candidates[0]


def dependency_span(data):
    cd, entries = directory(data)
    if data[cd - 16 : cd] != MAGIC:
        raise ValueError("missing APK signing block magic")
    (size,) = struct.unpack_from("<Q", data, cd - 24)
    start = cd - size - 8
    if size < 24 or start < 0 or struct.unpack_from("<Q", data, start)[0] != size:
        raise ValueError("invalid signing block sizes")
    # Ensure the exception cannot encompass bytes referenced by a ZIP entry.
    central = cd
    for _ in range(entries):
        (compressed,) = struct.unpack_from("<I", data, central + 20)
        (local,) = struct.unpack_from("<I", data, central + 42)
        if local + 30 > start or data[local : local + 4] != b"PK\x03\x04":
            raise ValueError("invalid local ZIP entry offset")
        payload = local + 30 + sum(struct.unpack_from("<2H", data, local + 26))
        if payload + compressed > start:
            raise ValueError("ZIP entry overlaps signing block")
        central += 46 + sum(struct.unpack_from("<3H", data, central + 28))
    pos = start + 8
    limit = cd - 24
    span = None
    signed = False
    while pos < limit:
        if limit - pos < 12:
            raise ValueError("truncated signing block pair")
        length, kind = struct.unpack_from("<QI", data, pos)
        stop = pos + 8 + length
        if length < 4 or stop > limit:
            raise ValueError("invalid signing block pair length")
        if kind == DEPENDENCY:
            if span is not None or length == 4:
                raise ValueError("ambiguous or empty dependency block")
            span = (pos + 12, stop)
        signed |= kind in SIGNATURES
        pos = stop
    if not signed or span is None:
        raise ValueError("expected a signature and one AGP dependency block")
    return span, entries


def equal_region(left, right, start, stop):
    return all(
        left[i : min(i + CHUNK, stop)] == right[i : min(i + CHUNK, stop)]
        for i in range(start, stop, CHUNK)
    )


def compare(left, right):
    (lo, hi), entries = dependency_span(left)
    other, other_entries = dependency_span(right)
    if len(left) != len(right) or other != (lo, hi) or other_entries != entries:
        return False, "different file size or signing block layout"
    if not equal_region(left, right, 0, lo) or not equal_region(left, right, hi, len(left)):
        return False, "different bytes outside the AGP dependency value"
    identical = equal_region(left, right, lo, hi)
    return True, f"entries={entries} ignored_bytes={hi - lo} identical={identical}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rebuilt", type=Path)
    args = parser.parse_args()
    try:
        with (
            args.original.open("rb") as a,
            args.rebuilt.open("rb") as b,
            mmap.mmap(a.fileno(), 0, access=mmap.ACCESS_READ) as left,
            mmap.mmap(b.fileno(), 0, access=mmap.ACCESS_READ) as right,
        ):
            ok, message = compare(left, right)
        print(message)
        return 0 if ok else 1
    except (OSError, ValueError, struct.error) as exc:
        print(f"invalid comparison: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

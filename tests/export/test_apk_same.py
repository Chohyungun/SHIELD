"""Synthetic ZIPs with inert signing-block values. No key or Android SDK required."""

import io
import struct
import zipfile

import pytest

from mobile.tools.apk_same import DEPENDENCY, MAGIC, compare, dependency_span

V2, V3, V31, PAD = 0x7109871A, 0xF05368C0, 0x1B93AD61, 0x42726577
PAIRS = [
    (V2, b"sig2"),
    (DEPENDENCY, b"abcd"),
    (PAD, b"\0\0"),
    (V3, b"sig3"),
    (V31, b"sig31"),
    (12, b"opaque"),
]


def apk(pairs=PAIRS, content=b"demo", comment=b"commentPK\x05\x06!", year=2025):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(zipfile.ZipInfo("classes.dex", (year, 1, 2, 1, 2, 4)), content)
        archive.comment = comment
    raw = stream.getvalue()
    end = len(raw) - len(comment) - 22
    (cd,) = struct.unpack_from("<I", raw, end + 16)
    body = b"".join(struct.pack("<QI", len(value) + 4, kind) + value for kind, value in pairs)
    size = struct.pack("<Q", len(body) + 24)
    block = size + body + size + MAGIC
    return (
        raw[:cd] + block + raw[cd : end + 16] + struct.pack("<I", cd + len(block)) + raw[end + 20 :]
    )


@pytest.mark.parametrize(
    "pairs", [PAIRS, PAIRS[::-1], PAIRS[1:] + PAIRS[:1], [(V3, b"s"), (DEPENDENCY, b"abcd")]]
)
def test_only_metadata_value_may_change(pairs):
    rebuilt = [(k, b"efgh" if k == DEPENDENCY else v) for k, v in pairs]
    assert compare(apk(pairs), apk(rebuilt))[0]
    assert "identical=True" in compare(apk(pairs), apk(pairs))[1]


@pytest.mark.parametrize("kind", [V2, V3, V31, PAD, 12])
def test_other_pair_values(kind):
    changed = [(k, bytes([v[0] ^ 1]) + v[1:] if k == kind else v) for k, v in PAIRS]
    assert not compare(apk(), apk(changed))[0]


@pytest.mark.parametrize(
    "other",
    [
        apk(PAIRS[::-1]),
        apk(content=b"Demo"),
        apk(comment=b"CommentPK\x05\x06!"),
        apk(year=2026),
        apk([(k, v + b"x" if k == DEPENDENCY else v) for k, v in PAIRS]),
        apk(PAIRS[:3] + [PAIRS[4], PAIRS[3]] + PAIRS[5:]),
    ],
)
def test_layout_and_zip_are_exact(other):
    assert not compare(apk(), other)[0]


@pytest.mark.parametrize(
    "pairs", [PAIRS + [PAIRS[1]], PAIRS[:1], PAIRS[1:2], [(V2, b"sig2"), (DEPENDENCY, b"")]]
)
def test_missing_or_ambiguous(pairs):
    with pytest.raises(ValueError):
        compare(apk(pairs), apk(pairs))


@pytest.mark.parametrize(
    "part",
    [
        "magic",
        "first-size",
        "tail-size",
        "short-pair",
        "long-pair",
        "directory",
        "entry-size",
        "entry-offset",
        "zip-tail",
    ],
)
def test_corrupt_structures_fail_even_when_identical(part):
    data = bytearray(apk())
    cd = data.index(b"PK\x01\x02")
    lo = dependency_span(data)[0][0]
    if part == "short-pair" or part == "long-pair":
        struct.pack_into("<Q", data, lo - 12, 3 if part == "short-pair" else 1 << 62)
    elif part in ("entry-size", "entry-offset"):
        struct.pack_into("<I", data, cd + (20 if part == "entry-size" else 42), cd)
    else:
        offset = {
            "magic": cd - 1,
            "first-size": data.index(b"demo") + 4,
            "tail-size": cd - 24,
            "directory": cd,
            "zip-tail": data.index(b"PK\x05\x06") + 20,
        }[part]
        data[offset] ^= 1
    with pytest.raises(ValueError):
        compare(data, data)

"""ZIP 읽기 시험 — 멤버 이름 디코딩 · 스트림 읽기 · CRC 검사(합성 ZIP 만)."""

import hashlib
import unicodedata
import zipfile

import pytest

from data.fixtures import corrupt_member, write_zip
from data.zipio import MemberReadError, list_members, read_member


def _names(path):
    with zipfile.ZipFile(path) as zf:
        return {e.name: e for e in list_members(zf)}


def test_utf8_flag_names(tmp_path):
    path = tmp_path / "a.zip"
    write_zip(path, [("폴더/303_1_x.json", b"{}")])
    e = _names(path)["폴더/303_1_x.json"]
    assert e.name_encoding == "utf8-flag" and not e.is_dir


def test_ascii_names(tmp_path):
    path = tmp_path / "a.zip"
    write_zip(path, [("303_1_x.json", b"{}")])
    assert _names(path)["303_1_x.json"].name_encoding == "ascii"


def test_cp949_names_without_utf8_flag(tmp_path):
    path = tmp_path / "a.zip"
    write_zip(path, [("도막떨어짐/303_1_x.json", b"{}")], name_encoding="cp949")
    with zipfile.ZipFile(path) as zf:
        assert not zf.infolist()[0].flag_bits & 0x800
    e = _names(path)["도막떨어짐/303_1_x.json"]
    assert e.name_encoding == "cp949"


def test_nfd_names_are_normalized(tmp_path):
    path = tmp_path / "a.zip"
    nfd = unicodedata.normalize("NFD", "핀홀/204_1_x.json")
    write_zip(path, [(nfd, b"{}")])
    e = _names(path)[unicodedata.normalize("NFC", nfd)]
    assert e.was_nfd


def test_read_member_returns_bytes_and_sha256(tmp_path):
    path = tmp_path / "a.zip"
    payload = b'{"images": []}' * 1000
    write_zip(path, [("a.json", payload)])
    with zipfile.ZipFile(path) as zf:
        (entry,) = list_members(zf)
        data, digest = read_member(zf, entry, chunk_size=1024)
    assert data == payload
    assert digest == hashlib.sha256(payload).hexdigest()


def test_crc_corruption_is_detected(tmp_path):
    path = tmp_path / "a.zip"
    write_zip(path, [("a.json", b"x" * 4096), ("b.json", b"y" * 4096)], stored=True)
    corrupt_member(path, "b.json")
    with zipfile.ZipFile(path) as zf:
        entries = {e.name: e for e in list_members(zf)}
        read_member(zf, entries["a.json"])
        with pytest.raises(MemberReadError):
            read_member(zf, entries["b.json"])


def test_write_zip_is_byte_deterministic(tmp_path):
    members = [("b.json", b"2"), ("a/한글.json", b"1")]
    write_zip(tmp_path / "1.zip", members)
    write_zip(tmp_path / "2.zip", members)
    assert (tmp_path / "1.zip").read_bytes() == (tmp_path / "2.zip").read_bytes()


def test_directory_entries_are_flagged(tmp_path):
    path = tmp_path / "a.zip"
    write_zip(path, [("dir/", b""), ("dir/a.json", b"{}")])
    names = _names(path)
    assert names["dir/"].is_dir and not names["dir/a.json"].is_dir

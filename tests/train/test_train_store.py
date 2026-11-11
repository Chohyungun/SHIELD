import hashlib
import json

import pytest

from training.store import (
    attempt_name,
    complete_attempts,
    find_by_sha,
    find_complete,
    publish_bytes,
)


def _listing(d):
    return sorted((p.name, p.read_bytes()) for p in d.iterdir())


def test_attempt_name():
    assert attempt_name("round_0007.pt", 1) == "round_0007.pt"
    assert attempt_name("round_0007.pt", 2) == "round_0007.attempt2.pt"
    assert attempt_name("metrics_round_0001.json", 3) == "metrics_round_0001.attempt3.json"


def test_publish_new_writes_file_and_markers(tmp_path):
    pub = publish_bytes(b"abc", tmp_path, "round_0001.pt")
    sha = hashlib.sha256(b"abc").hexdigest()
    assert (pub.path.name, pub.sha256, pub.size, pub.reused, pub.attempt) == (
        "round_0001.pt",
        sha,
        3,
        False,
        1,
    )
    assert (tmp_path / "round_0001.pt.sha256").read_text() == f"{sha}  round_0001.pt\n"
    marker = json.loads((tmp_path / "round_0001.pt.complete.json").read_text())
    assert marker == {"name": "round_0001.pt", "sha256": sha, "size": 3}


def test_republish_same_bytes_is_idempotent(tmp_path):
    publish_bytes(b"abc", tmp_path, "round_0001.pt")
    before = _listing(tmp_path)
    pub = publish_bytes(b"abc", tmp_path, "round_0001.pt")
    assert pub.reused and pub.attempt == 1
    assert _listing(tmp_path) == before


def test_partial_file_is_preserved_and_attempt2_completes(tmp_path):
    (tmp_path / "round_0001.pt").write_bytes(b"ab")  # 부분 업로드 흔적, 표지 없음
    pub = publish_bytes(b"abc", tmp_path, "round_0001.pt")
    assert pub.path.name == "round_0001.attempt2.pt" and pub.attempt == 2
    assert (tmp_path / "round_0001.pt").read_bytes() == b"ab"
    assert find_complete(tmp_path, "round_0001.pt").path.name == "round_0001.attempt2.pt"


def test_full_copy_without_markers_is_reused(tmp_path):
    (tmp_path / "round_0001.pt").write_bytes(b"abc")  # 복사는 끝났지만 표지 전에 중단
    pub = publish_bytes(b"abc", tmp_path, "round_0001.pt")
    assert pub.reused and pub.attempt == 1
    assert (tmp_path / "round_0001.pt.complete.json").exists()


def test_complete_with_other_hash_goes_to_next_attempt(tmp_path):
    publish_bytes(b"one", tmp_path, "round_0001.pt")
    pub = publish_bytes(b"two", tmp_path, "round_0001.pt")
    assert pub.attempt == 2
    assert (tmp_path / "round_0001.pt").read_bytes() == b"one"


def test_find_complete_ignores_tampered_attempt(tmp_path):
    publish_bytes(b"one", tmp_path, "round_0001.pt")
    publish_bytes(b"two", tmp_path, "round_0001.pt")
    (tmp_path / "round_0001.attempt2.pt").write_bytes(b"XXX")  # 표지와 해시가 어긋남
    found = find_complete(tmp_path, "round_0001.pt")
    assert found.path.name == "round_0001.pt"
    assert find_complete(tmp_path, "round_0009.pt") is None


def test_exclusive_refuses_different_content(tmp_path):
    publish_bytes(b"one", tmp_path, "result.json", exclusive=True)
    with pytest.raises(FileExistsError):
        publish_bytes(b"two", tmp_path, "result.json", exclusive=True)
    assert (tmp_path / "result.json").read_bytes() == b"one"
    assert publish_bytes(b"one", tmp_path, "result.json", exclusive=True).reused


def test_oserror_is_retried_with_backoff(tmp_path, monkeypatch):
    from training import store

    calls, sleeps = {"n": 0}, []
    real = store._write_exclusive

    def flaky(path, data):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("transient")
        return real(path, data)

    monkeypatch.setattr(store, "_write_exclusive", flaky)
    pub = publish_bytes(b"abc", tmp_path, "x.bin", retries=2, backoff_s=1.0, sleep=sleeps.append)
    assert pub.size == 3 and len(sleeps) == 1


def test_oserror_beyond_retries_raises(tmp_path, monkeypatch):
    from training import store

    def broken(path, data):
        raise OSError("down")

    monkeypatch.setattr(store, "_write_exclusive", broken)
    with pytest.raises(OSError):
        publish_bytes(b"abc", tmp_path, "x.bin", retries=1, backoff_s=0.0, sleep=lambda s: None)


def test_complete_attempts_and_find_by_sha(tmp_path):
    a = publish_bytes(b"first", tmp_path, "x.bin")
    b = publish_bytes(b"second", tmp_path, "x.bin")
    (tmp_path / attempt_name("x.bin", 3)).write_bytes(b"partial")  # 표지 없는 부분본
    assert [p.attempt for p in complete_attempts(tmp_path, "x.bin")] == [1, 2]
    assert find_by_sha(tmp_path, "x.bin", a.sha256).path == a.path
    assert find_by_sha(tmp_path, "x.bin", b.sha256).attempt == 2
    assert find_by_sha(tmp_path, "x.bin", "0" * 64) is None
    assert complete_attempts(tmp_path / "none", "x.bin") == []

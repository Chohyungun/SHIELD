import hashlib
import io
import json
from time import monotonic

import pytest

from llm import approval
from llm import report6_snapshot as snapshot


def blob_sha(value):
    return hashlib.sha1(f"blob {len(value)}\0".encode() + value).hexdigest()


@pytest.fixture
def model(tmp_path, monkeypatch):
    home = tmp_path.resolve() / "hf"
    home.mkdir()
    monkeypatch.setattr(snapshot, "MODEL_HOME", home)
    monkeypatch.setattr(snapshot, "WORK_BYTES", 0)
    monkeypatch.setattr(snapshot.sys, "platform", "linux")
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    contents = {"config.json": b"{}", "model.safetensors": b"example weights"}
    files = []
    for name, value in contents.items():
        sha = hashlib.sha256(value).hexdigest()
        pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {len(value)}\n".encode()
        lfs = name.endswith("safetensors")
        files.append({"path": name, "bytes": len(value), "sha256": sha,
                      "git_storage": "lfs" if lfs else "blob", "git_blob_sha1": blob_sha(pointer if lfs else value)})
    pin = {"model_id": snapshot.MODEL_ID, "revision": snapshot.MODEL_REVISION, "files": files,
           "total_bytes": sum(map(len, contents.values()))}
    target = home / f"qwen3.5-2b-{snapshot.MODEL_REVISION}"
    return target, pin, contents


def populate(target, contents):
    target.mkdir()
    for name, value in contents.items():
        (target / name).write_bytes(value)


def select(target, pin):
    return snapshot.select_snapshot(target, pin, "a" * 64, deadline=monotonic() + 5)


def test_reuses_verified_sibling_without_writing_or_downloading(model, monkeypatch):
    target, pin, contents = model
    saved = target.with_name(target.name + "-saved")
    populate(saved, contents)
    old_receipt = saved / "RECEIPT.json"
    old_receipt.write_bytes(b"unrelated historical receipt")

    def unexpected_network(*args, **kwargs):
        pytest.fail("a verified snapshot must not request the network")

    monkeypatch.setattr(approval, "urlopen", unexpected_network)
    selected, receipt = select(target, pin)
    assert selected == saved and receipt["selection"] == "reused"
    assert receipt["files"]["model.safetensors"]["git_blob_sha1"] == pin["files"][1]["git_blob_sha1"]
    assert old_receipt.read_bytes() == b"unrelated historical receipt"
    assert not target.exists()
    separate = target.parent / "selection.json"
    separate.write_text(json.dumps(receipt))
    assert approval.verify_snapshot(selected, pin, "a" * 64, receipt_path=separate) == receipt
    with pytest.raises(approval.GateError, match="승인 기록 불일치"):
        approval.verify_snapshot(target, pin, "a" * 64, receipt_path=separate)


def test_terminal_snapshot_requires_offline_reuse(model, monkeypatch):
    target, pin, contents = model
    monkeypatch.delenv("COLAB_RELEASE_TAG")
    populate(target, contents)
    with pytest.raises(approval.GateError, match="기존 snapshot"):
        snapshot.select_snapshot(target, pin, "a" * 64, deadline=monotonic() + 5, model_home=target.parent)
    chosen, receipt = snapshot.select_snapshot(target, pin, "a" * 64, deadline=monotonic() + 5,
                                               model_home=target.parent, reuse_only=True)
    assert chosen == target and receipt["selection"] == "reused"


@pytest.mark.parametrize("corrupt", [None, b"x", b"[]"])
def test_incomplete_or_mismatched_snapshot_gets_a_fresh_directory(model, monkeypatch, corrupt):
    target, pin, contents = model
    populate(target, {"model.safetensors": contents["model.safetensors"]})
    if corrupt is not None:
        (target / "config.json").write_bytes(corrupt)
    calls = []

    def receive(url, *, timeout):
        calls.append(url)
        return io.BytesIO(contents[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(approval, "urlopen", receive)
    chosen, receipt = select(target, pin)
    assert chosen != target and receipt["selection"] == "downloaded"
    assert all(f"/resolve/{snapshot.MODEL_REVISION}/" in url for url in calls)
    assert len(calls) == len(contents)
    assert (chosen / "RECEIPT.json").exists()
    assert (target / "model.safetensors").read_bytes() == contents["model.safetensors"]
    if corrupt is None:
        assert not (target / "config.json").exists()
    else:
        assert (target / "config.json").read_bytes() == corrupt
    next_choice, next_receipt = select(target, pin)
    assert next_choice == chosen and next_receipt["selection"] == "reused"
    assert len(calls) == len(contents)


def test_approved_blob_pin_is_enforced_even_when_file_sha_matches(model):
    target, pin, contents = model
    populate(target, contents)
    pin["files"][1]["git_blob_sha1"] = "1" * 40
    with pytest.raises(approval.GateError, match="Git blob"):
        snapshot.approved_files(target, pin)


def test_retry_after_interrupted_receive_preserves_partial_directory(model, monkeypatch):
    target, pin, contents = model
    interrupted = True

    def receive(url, *, timeout):
        name = url.rsplit("/", 1)[1]
        if interrupted and name == "model.safetensors":
            return io.BytesIO(contents[name][:4])
        return io.BytesIO(contents[name])

    monkeypatch.setattr(approval, "urlopen", receive)
    with pytest.raises(approval.GateError, match="크기 불일치"):
        select(target, pin)
    partial, = target.parent.glob(f"{target.name}-fresh-*")
    assert not (partial / "RECEIPT.json").exists()
    interrupted = False
    chosen, receipt = select(target, pin)
    assert chosen != partial and receipt["selection"] == "downloaded"
    assert (partial / "model.safetensors").read_bytes() == contents["model.safetensors"][:4]

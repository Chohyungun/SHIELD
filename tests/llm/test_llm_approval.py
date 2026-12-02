import copy
import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from llm import approval as a


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(a.platform, "system", lambda: "Linux")
    monkeypatch.setenv("COLAB_RELEASE_TAG", "synthetic-test")
    monkeypatch.setattr(a, "VM_ROOT", tmp_path / "vm")
    license_file = tmp_path / "LICENSE.txt"
    license_file.write_text("synthetic license fixture, not a real model approval")
    payloads = {"config.json": b'{}', "tokenizer_config.json": b'{}',
                "model.safetensors": b"synthetic fixture only"}
    files = []
    for name, content in payloads.items():
        files.append({"path": name, "bytes": len(content),
                      "git_blob_sha1": hashlib.sha1(
                          b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest(),
                      **({"sha256": hashlib.sha256(content).hexdigest()}
                         if name.endswith("safetensors") else {})})
    doc = {"schema_version": "nova508.llm.download-approval.v1", "approved": True,
           "gate_sha256": a.GATE_SHA256, "destination": "colab_only",
           "model_id": "Qwen/Qwen3-1.7B", "purpose": "generation_smoke", "revision": "a" * 40,
           "license": {"spdx": "Apache-2.0", "text_file": "LICENSE.txt",
                       "sha256": a.file_sha256(license_file)},
           "files": files, "total_bytes": sum(len(x) for x in payloads.values())}
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(doc))
    slot = tmp_path / "slot.json"
    slot.write_text(json.dumps({"e01_clearance": True, "smoke_only": True,
                               "gpu_budget_seconds": 60,
                               "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat()}))
    calls = []

    def fake_open(url, timeout):
        assert timeout == 60
        calls.append(url)
        return io.BytesIO(payloads[url.rsplit("/", 1)[-1]])

    monkeypatch.setattr(a, "urlopen", fake_open)
    return path, doc, slot, payloads, calls


def download(setup, root):
    path, _, slot, _, _ = setup
    return a.download(path, a.file_sha256(path), root, slot, a.file_sha256(slot))


def test_valid_receive_is_pinned_verified_and_exclusive(setup, tmp_path):
    path, doc, _, payloads, calls = setup
    root = download(setup, tmp_path / "vm/new")
    receipt = a.verify_snapshot(root, doc, a.file_sha256(path))
    assert len(calls) == 3
    assert all("/resolve/" + "a" * 40 + "/" in url for url in calls)
    assert set(receipt["files"]) == set(payloads)
    with pytest.raises(FileExistsError):
        download(setup, root)
    assert len(calls) == 3  # 기존 폴더에서 수신을 재개하지 않는다.


@pytest.mark.parametrize("platform,tag", [("Darwin", "present"), ("Linux", "")])
def test_mac_or_missing_colab_is_rejected_before_network(setup, tmp_path, monkeypatch, platform, tag):
    monkeypatch.setattr(a.platform, "system", lambda: platform)
    monkeypatch.setenv("COLAB_RELEASE_TAG", tag)
    with pytest.raises(a.GateError):
        download(setup, tmp_path / "vm/new")
    assert setup[-1] == []


@pytest.mark.parametrize("name", ["main", "../escape", "a" * 39])
def test_unpinned_revision_rejected(setup, tmp_path, name):
    path, doc, *_ = setup
    doc["revision"] = name
    path.write_text(json.dumps(doc))
    with pytest.raises(a.GateError):
        download(setup, tmp_path / "vm/new")
    assert setup[-1] == []


@pytest.mark.parametrize("name", ["../model", "/content/model", "a/../model", "a\\model", "."])
def test_unsafe_paths_rejected_before_network(setup, tmp_path, name):
    path, doc, *_ = setup
    doc["files"][0]["path"] = name
    path.write_text(json.dumps(doc))
    with pytest.raises(a.GateError):
        download(setup, tmp_path / "vm/new")
    assert setup[-1] == []


@pytest.mark.parametrize("mutation", ["unapproved", "other_model", "bytes", "duplicate", "code"])
def test_approval_scope_and_manifest_validation(setup, tmp_path, mutation):
    path, doc, *_ = setup
    if mutation == "unapproved":
        doc["approved"] = False
    elif mutation == "other_model":
        doc["model_id"] = "Qwen/Qwen3-VL-4B-Instruct"
    elif mutation == "bytes":
        doc["files"][0]["bytes"] = True
    elif mutation == "duplicate":
        doc["files"].append(copy.deepcopy(doc["files"][0]))
    else:
        doc["files"][0]["path"] = "custom.py"
    path.write_text(json.dumps(doc))
    with pytest.raises(a.GateError):
        download(setup, tmp_path / "vm/new")
    assert setup[-1] == []


def test_approval_and_license_tampering_rejected(setup):
    path, _, *_ = setup
    digest = a.file_sha256(path)
    path.write_text(path.read_text() + " ")
    with pytest.raises(a.GateError, match="승인 기록"):
        a.load_approval(path, digest)
    (path.parent / "LICENSE.txt").write_text("changed")
    with pytest.raises(a.GateError, match="라이선스"):
        a.load_approval(path, a.file_sha256(path))


@pytest.mark.parametrize("mutation", ["e01", "budget", "expired", "naive"])
def test_slot_fail_closed_before_network(setup, tmp_path, mutation):
    _, _, path, *_ = setup
    slot = json.loads(path.read_text())
    if mutation == "e01":
        slot["e01_clearance"] = False
    elif mutation == "budget":
        slot["gpu_budget_seconds"] = 901
    elif mutation == "expired":
        slot["expires_at"] = "2020-01-01T00:00:00+00:00"
    else:
        slot["expires_at"] = "2100-01-01T00:00:00"
    path.write_text(json.dumps(slot))
    with pytest.raises(a.GateError):
        download(setup, tmp_path / "vm/new")
    assert setup[-1] == []


def test_vm_destination_and_symlink_escape_rejected(setup, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (tmp_path / "vm").mkdir()
    (tmp_path / "vm/link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(a.GateError):
        download(setup, tmp_path / "vm/link/new")
    assert setup[-1] == []


@pytest.mark.parametrize("corruption", ["wrong_size", "wrong_hash"])
def test_bad_download_never_writes_receipt(setup, tmp_path, corruption):
    setup[3]["model.safetensors"] = (
        b"too long" * 100 if corruption == "wrong_size" else b"X" * len(setup[3]["model.safetensors"]))
    root = tmp_path / "vm/new"
    with pytest.raises(a.GateError):
        download(setup, root)
    assert not (root / "RECEIPT.json").exists()


def test_receipt_does_not_hide_post_download_tampering(setup, tmp_path):
    path, doc, *_ = setup
    root = download(setup, tmp_path / "vm/new")
    (root / "config.json").write_bytes(b'[]')
    receipt = json.loads((root / "RECEIPT.json").read_text())
    receipt["files"]["config.json"]["sha256"] = a.file_sha256(root / "config.json")
    (root / "RECEIPT.json").write_text(json.dumps(receipt))
    with pytest.raises(a.GateError, match="Git blob"):
        a.verify_snapshot(root, doc, a.file_sha256(path))


@pytest.mark.skip(reason="별도로 발급된 실행 승인 자료가 필요합니다.")
def test_real_approval_records_are_complete_and_models_separate():
    directory = Path("configs/llm/approvals")
    models = []
    runtimes = set()
    for path in sorted(directory.glob("*.json")):
        if json.loads(path.read_bytes()).get("schema_version") == "nova508.llm.runtime-approval.v1":
            runtimes.add(path.stem)
            continue
        doc = a.load_approval(path, a.file_sha256(path))
        models.append(doc["model_id"])
    assert runtimes == {"runtime", "runtime_report6_qwen35"}
    assert set(models) == set(a.MODEL_IDS)

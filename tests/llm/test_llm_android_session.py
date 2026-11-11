import json
import re
import subprocess
import sys

import pytest

from llm.android.embedding import verify_inputs
from llm.android.session import emulator, native, push_checked, temporary_directory
from llm.approval import GateError, file_sha256


def test_android_session_refuses_real_devices_or_wrong_abi(monkeypatch, tmp_path):
    def check(command, **kwargs):
        return "device\n" if command[-1] == "get-state" else "x86_64\n"

    monkeypatch.setattr(subprocess, "check_output", check)
    with pytest.raises(GateError):
        emulator(tmp_path / "adb", "physical-device")
    with pytest.raises(GateError):
        emulator(tmp_path / "adb", "emulator-5554")


def test_device_transfer_checks_destination_hash(monkeypatch, tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"synthetic transferred bytes")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "0" * 64 + "  /remote\n")
    with pytest.raises(GateError):
        push_checked(["synthetic-adb"], path, "/remote")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: file_sha256(path) + "  /remote\n")
    push_checked(["synthetic-adb"], path, "/remote")


def test_cleanup_only_removes_own_uuid_and_preserves_first_error(monkeypatch):
    commands = []

    def call(command, **kwargs):
        commands.append(command)
        if "rm" in command:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", call)
    with (pytest.raises(GateError, match="first failure"),
          temporary_directory(["synthetic-adb"]) as remote):
        assert re.fullmatch(r"/data/local/tmp/nova508_llm-[0-9a-f]{32}", remote)
        raise GateError("first failure")
    assert commands[0][-1] == commands[-1][-1] == remote


def test_android_failure_keeps_streams_and_remote_timeout_command(tmp_path):
    fake = tmp_path / "adb.py"
    fake.write_text("import sys; print('raw output'); print('first native error',file=sys.stderr); sys.exit(7)")
    with pytest.raises(subprocess.CalledProcessError) as error:
        native([sys.executable, str(fake)], ["binary", "-ngl", "0"], tmp_path / "logs", "failed")
    assert error.value.returncode == 7 and "first native error" in error.value.stderr
    record = json.loads((tmp_path / "logs/failed.process.json").read_text())
    assert "timeout -s KILL 175" in record["command"][-1]
    assert (tmp_path / "logs/failed.stdout.txt").read_text() == "raw output\n"
    assert (tmp_path / "logs/failed.stderr.txt").read_text() == "first native error\n"


def embedding_fixture(tmp_path):
    model, binary = tmp_path / "model-Q4_K_M.gguf", tmp_path / "binary"
    model.write_bytes(b"GGUF synthetic embedding")
    binary.write_bytes(b"synthetic Android binary")
    vector = [1.0] + [0.0] * 1023
    approval = {"purpose": "embedding", "model_id": "synthetic", "revision": "fixed"}
    receipt = {"model_id": "synthetic", "revision": "fixed", "approval_sha256": "a" * 64}
    paths = {name: tmp_path / (name + ".json") for name in ("reference", "q4", "receipt", "build")}
    paths["receipt"].write_text(json.dumps(receipt))
    ref = {"schema_version": "nova508.llm.embedding-reference.v1", **receipt,
           "receipt_sha256": file_sha256(paths["receipt"]), "vectors": [vector] * 3,
           "prompts_with_eos": ["synthetic<EOS>"] * 3, "pooling": "last_non_padding_token", "normalize": "L2"}
    paths["reference"].write_text(json.dumps(ref))
    quant = {"reference_sha256": file_sha256(paths["reference"]),
             "model_sha256": file_sha256(model), "vectors": [vector] * 3}
    paths["q4"].write_text(json.dumps(quant))
    build = {"runtime_revision": "fixed-runtime", "abi": "arm64-v8a",
             "binaries": {"llama-embedding": file_sha256(binary)}}
    paths["build"].write_text(json.dumps(build))
    hashes = {name: file_sha256(paths[name]) for name in ("reference", "q4", "build")}
    hashes.update(approval="a" * 64, runtime_revision="fixed-runtime")
    return model, binary, paths, approval, hashes


def test_embedding_requires_full_model_reference_receipt_and_binary_chain(tmp_path):
    model, binary, paths, approval, hashes = embedding_fixture(tmp_path)

    def verify():
        return verify_inputs(model, paths["reference"], paths["q4"], paths["receipt"],
                             paths["build"], binary, approval, hashes)

    assert verify()[0]["pooling"] == "last_non_padding_token"
    model.write_bytes(b"GGUF changed embedding")
    with pytest.raises(GateError):
        verify()


def test_embedding_rejects_changed_source_receipt(tmp_path):
    model, binary, paths, approval, hashes = embedding_fixture(tmp_path)
    paths["receipt"].write_text('{}')
    with pytest.raises(GateError):
        verify_inputs(model, paths["reference"], paths["q4"], paths["receipt"],
                      paths["build"], binary, approval, hashes)

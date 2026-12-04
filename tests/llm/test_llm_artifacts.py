import hashlib
import json
from pathlib import Path

import pytest

from llm.android.build import build_commands
from llm.android.run import check_transfer, completion_arguments
from llm.approval import GateError
from llm.embedding_probe import compare_vectors, last_token_pool
from llm.quantize import conversion_commands, verify_merged


def test_converter_never_uses_remote_or_download_flags():
    commands = conversion_commands(Path("/source"), Path("/merged"), Path("/out"), Path("/quant"))
    assert all("--remote" not in command for command in commands)
    assert commands[1][-1] == "Q4_K_M"
    assert "--mmproj" not in commands[0]


def test_quantization_requires_unchanged_self_merged_files(tmp_path):
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_bytes(b"{}")
    record = {"schema_version": "nova508.llm.synthetic-smoke.v1", "optimizer_steps": 2,
              "selected": False, "merged_files": {"config.json": hashlib.sha256(b"{}").hexdigest()}}
    path = tmp_path / "SMOKE.json"
    path.write_text(json.dumps(record))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert verify_merged(path, digest)[1] == merged
    (merged / "config.json").write_bytes(b"[]")
    with pytest.raises(GateError, match="내용 변경"):
        verify_merged(path, digest)


def test_android_build_needs_local_toolchain_and_disables_network(tmp_path):
    with pytest.raises(GateError):
        build_commands(tmp_path / "src", tmp_path / "out", tmp_path / "ndk", tmp_path / "cmake")
    toolchain = tmp_path / "ndk/build/cmake/android.toolchain.cmake"
    toolchain.parent.mkdir(parents=True)
    toolchain.touch()
    cmake = tmp_path / "cmake"
    cmake.write_text("synthetic executable fixture")
    cmake.chmod(0o700)
    commands = build_commands(tmp_path / "src", tmp_path / "out", tmp_path / "ndk", cmake)
    assert "-DANDROID_ABI=arm64-v8a" in commands[0]
    assert "-DLLAMA_OPENSSL=OFF" in commands[0]
    assert "-DLLAMA_CURL=OFF" in commands[0]
    assert "llama-completion" in commands[1]
    assert "llama-embedding" in commands[1]


def test_transfer_refuses_fp16_outside_path_and_oversize(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    model = root / "model-Q4_K_M.gguf"
    model.write_bytes(b"GGUFsynthetic")
    check_transfer(model, root)
    with pytest.raises(GateError, match="지정"):
        check_transfer(model, tmp_path / "other")
    extra = root / "extra-Q4.gguf"
    with extra.open("wb") as stream:
        stream.truncate(4_000_000_001)  # sparse fixture: 저장 공간을 채우지 않는다.
    with pytest.raises(GateError, match="4 GB"):
        check_transfer(model, root)


def test_emulator_generation_does_not_retemplate_or_download():
    command = completion_arguments("binary", "model", "prompt-file")
    assert "--no-conversation" in command
    assert command[command.index("-f") + 1] == "prompt-file"
    assert "--hf-repo" not in command
    assert command[command.index("-ngl") + 1] == "0"


def test_last_token_pool_handles_both_padding_directions_and_rejects_empty_rows():
    torch = pytest.importorskip("torch")

    hidden = torch.tensor([[[10.], [11.], [12.]], [[20.], [21.], [22.]]])
    mask = torch.tensor([[0, 1, 1], [1, 1, 0]])
    assert last_token_pool(hidden, mask).tolist() == [[12.], [21.]]
    with pytest.raises(GateError):
        last_token_pool(hidden, torch.tensor([[0, 0, 0], [1, 1, 0]]))


def test_embedding_dimension_norm_and_synthetic_top1():
    left = [1.] + [0.] * 1023
    right = [0., 1.] + [0.] * 1022
    reference = [left, right, left]
    assert compare_vectors(reference, reference)["same_top1"] is True
    assert compare_vectors(reference, [right, left, left])["same_top1"] is False
    with pytest.raises(GateError, match="차원"):
        compare_vectors(reference, [[1.], right, left])
    with pytest.raises(GateError, match="정규화"):
        compare_vectors(reference, [[2.] + [0.] * 1023, right, left])

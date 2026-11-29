import ast
import base64
import hashlib
import json
from pathlib import Path

import pytest

from llm.approval import load_approval
from llm.build_notebook import create_notebook
from llm.manual_smoke import publish


@pytest.mark.skip(reason="별도로 발급된 실행 승인 자료가 필요합니다.")
def test_notebook_materializes_hash_pinned_code_and_approvals(tmp_path):
    notebook = create_notebook(Path.cwd(), "synthetic/nova508_work")
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for source in code:
        ast.parse(source)
    env = {}
    for node in ast.parse(code[0]).body:
        if isinstance(node, ast.Assign):
            assert isinstance(node.value, ast.Call)
            assert ast.unparse(node.value.func) == "json.loads"
            env[node.targets[0].id] = json.loads(ast.literal_eval(node.value.args[0]))
    assert env["PARAMS"]["formal_sft"] is False
    assert env["PARAMS"]["runtime_protocol_revision"] == 4
    assert env["PARAMS"]["runtime_cache_required"] is True
    policy = env["PARAMS"]["runtime_build_policy"]
    assert "-DCMAKE_CUDA_ARCHITECTURES=75" in policy["cmake_options"]
    assert "-DGGML_CUDA_FA=OFF" in policy["cmake_options"]
    assert policy["parallelism"] == "nproc" and policy["prebuilt_download"] is False
    assert policy["notebook_timeout_seconds"] > policy["build_timeout_seconds"] > 1800
    assert set(env["PARAMS"]["approval_sha256"]) == {"vl2b", "text17b", "embedding06b"}
    for name, encoded in env["PAYLOAD"].items():
        content = base64.b64decode(encoded)
        assert hashlib.sha256(content).hexdigest() == env["PARAMS"]["code_files_sha256"][name]
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    for tag, digest in env["PARAMS"]["approval_sha256"].items():
        load_approval(tmp_path / "configs/llm/approvals" / (tag + ".json"), digest)
    assert all(not c.get("outputs") and c.get("execution_count") is None
               for c in notebook["cells"] if c["cell_type"] == "code")


def test_notebook_rejects_unapproved_output_root():
    for path in ("../nova508_work", "/nova508_work", "other"):
        with pytest.raises(ValueError):
            create_notebook(Path.cwd(), path)


def test_drive_publish_is_verified_and_never_overwrites(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"synthetic publication")
    target = tmp_path / "new/file"
    publish(source, target)
    assert target.read_bytes() == source.read_bytes()
    source.write_bytes(b"changed")
    with pytest.raises(FileExistsError):
        publish(source, target)
    assert target.read_bytes() == b"synthetic publication"

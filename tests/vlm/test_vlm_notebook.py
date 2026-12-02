import json
import zipfile

import pytest
import yaml

from vlm import notebook_build as nb
from vlm.drive_copy import DestinationExists, copy_new

LEGACY = {k: f"value-{k}" for k in nb.LEGACY_KEYS}


def local_config(tmp_path):
    legacy = tmp_path / "params.json"
    legacy.write_text(json.dumps(LEGACY))
    cfg = tmp_path / "vlm.yaml"
    cfg.write_text(yaml.safe_dump({"legacy_params_json": str(legacy), "colab_drive_project": "/content/drive/MyDrive/P",
                                   "a_checkpoint_id": "CKPT", "legacy_support_zip_name": "s.zip",
                                   "mac_drive_project": str(tmp_path / "mount")}))
    return cfg


def test_support_zip_is_deterministic_and_complete():
    a, b = nb.support_zip(), nb.support_zip()
    assert a == b
    with zipfile.ZipFile(__import__("io").BytesIO(a)) as z:
        manifest = json.loads(z.read("MANIFEST.json"))
        assert set(manifest) == set(nb.SUPPORT_FILES)
        assert not any(n.startswith(("data/", "tests/")) for n in z.namelist())


def test_c4_notebook_has_no_key_path_no_outputs_and_no_writes(tmp_path):
    out = nb.build(tmp_path / "out", "V-20261108", local_config(tmp_path))
    body = (tmp_path / "out" / out["notebook"]["name"]).read_text()
    doc = json.loads(body)
    code = "".join("".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code")
    assert all(c.get("outputs", []) == [] for c in doc["cells"])
    for banned in ("getpass", "API 키", "api.deepseek", ".post(", "upload/drive", "Authorization", "sk-"):
        assert banned not in code
    assert "value-cold_id" in code and "/content/drive/MyDrive/P/nova508_work/vlm/V-20261108" in code
    assert out["support"]["name"] in code and out["support"]["sha256"] in code


def test_copy_new_refuses_existing_and_verifies(tmp_path):
    src = tmp_path / "a.bin"
    src.write_bytes(b"abc")
    dest = tmp_path / "dest"
    receipt = copy_new(src, dest, create_dir=True)
    assert receipt["bytes"] == 3 and (dest / "a.bin").read_bytes() == b"abc"
    src.write_bytes(b"changed")
    with pytest.raises(DestinationExists):
        copy_new(src, dest)
    assert (dest / "a.bin").read_bytes() == b"abc"


def test_every_code_cell_compiles_and_params_cell_executes(tmp_path):
    out = nb.build(tmp_path / "out", "V-20261108", local_config(tmp_path), suffix="_r2")
    assert out["notebook"]["name"].endswith("_r2.ipynb")
    doc = json.loads((tmp_path / "out" / out["notebook"]["name"]).read_text())
    code = [c for c in doc["cells"] if c["cell_type"] == "code"]
    assert nb.compile_cells(doc) == len(code) == 4
    namespace = {}
    exec(compile("".join(code[0]["source"]), "<cell 1>", "exec"), namespace)  # JSON booleans in a Python cell would raise NameError.
    params = namespace["PARAMS"]
    assert params["scope_dry_run"] is True and params["watchdog_seconds"] == 60
    assert namespace["SUPPORT"]["sha256"] == out["support"]["sha256"]


def test_compile_cells_rejects_syntax_errors():
    bad = {"cells": [{"cell_type": "code", "source": ["x = (\n"]}]}
    with pytest.raises(SyntaxError):
        nb.compile_cells(bad)


def test_scratch_cell_r3_compiles_and_targets_new_support(tmp_path):
    out = nb.build(tmp_path / "out", "V-20261108", local_config(tmp_path), suffix="_r3")
    text = (tmp_path / "out" / out["scratch"]["name"]).read_text()
    compile(text, "<scratch>", "exec")
    assert out["support"]["name"] in text and out["support"]["sha256"] in text
    assert "rerun_loaded" in text and "del sys.modules" in text
    for banned in ("getpass", "api.deepseek", ".post(", "upload/drive", "drive.mount"):
        assert banned not in text


def test_scratch_cell_r4_runs_scope_only_and_requires_r3_report(tmp_path):
    out = nb.build(tmp_path / "out", "V-20261108", local_config(tmp_path), suffix="_r4")
    text = (tmp_path / "out" / out["scratch"]["name"]).read_text()
    compile(text, "<scratch r4>", "exec")
    assert out["scratch"]["name"] == "V_C4_r4_스크래치셀_20261108.py"
    assert "run_scope_only" in text and "rerun_loaded" not in text
    assert "assert Path('/content/V_c4r3_report.json').exists()" in text
    assert out["support"]["sha256"] in text
    for banned in ("getpass", "api.deepseek", ".post(", "upload/drive", "drive.mount"):
        assert banned not in text


def test_b4_notebook_new_runtime_key_only_in_paid_cell(tmp_path):
    import ast

    from vlm import pilot
    out = nb.build_b4(tmp_path / "out", "V-20261108", local_config(tmp_path))
    assert out["notebook"]["name"] == "V_pilot_B4_진단재개_20261111.ipynb"
    notebook = json.loads((tmp_path / "out" / out["notebook"]["name"]).read_text())
    assert nb.compile_cells(notebook) == 5
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert all(not c.get("outputs") for c in notebook["cells"] if c["cell_type"] == "code")
    setup, mount, prep, paid, replay_cell = code
    assert ast.literal_eval(nb.B4_EXPECTED_LITERAL) == pilot.B4_EXPECTED
    assert nb.B4_EXPECTED_LITERAL in mount and nb.PILOT_CAPS_LITERAL in mount and nb.PILOT_CAPS_LITERAL in paid
    for body in (setup, mount, prep, replay_cell):
        assert "getpass" not in body and "run_diag_b4" not in body
    assert "prepare()" in prep and "recover_ledger()" in prep and nb.ANNOTATIONS["sha256"] in prep
    assert "getpass.getpass(" in paid and "GetPassWarning" in paid and "del _key" in paid
    assert "run_diag_b4(_key)" in paid and "prepare()" not in paid
    assert paid.index("20 * V_pilot_mod.DIAG_RESERVE <= Decimal('0.45')") < paid.index("getpass.getpass(")
    for body in code:
        for banned in ("sk-", "rclone", ".post(", "upload/drive", "print(_key", "run_pilot", "continue_pilot"):
            assert banned not in body
    assert "V_pilot_prep_b4.json" in setup and "CPU" in mount
    with zipfile.ZipFile(tmp_path / "out" / out["support"]["name"]) as z:
        assert "vlm/diag_table.py" in z.namelist()

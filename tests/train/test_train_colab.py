import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

import pytest
from train_fixtures import make_synthetic_subset

from training.colab_entry import (
    CodeIntegrityError,
    build_parser,
    env_record,
    extract_code,
    main,
    make_code_snapshot,
    mount_smoke,
    record_cost,
    run_entry,
    verify_code_dir,
)
from training.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "training/colab/runner.ipynb"


def _head():
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def _tree_hashes(root: Path) -> dict[str, str]:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in files}


def test_mount_smoke_writes_unique_file(tmp_path):
    work = tmp_path / "drive/nova508_work"
    work.mkdir(parents=True)
    a, b = mount_smoke(work), mount_smoke(work)
    assert a["path"] != b["path"] and a["ok"] and b["ok"]
    assert Path(a["path"]).parent == work / "runs/_smoke"
    assert sha256_file(Path(a["path"])) == a["sha256"]
    with pytest.raises(FileNotFoundError):
        mount_smoke(tmp_path / "not-mounted")


def test_env_record_has_versions_without_network(no_network):
    rec = env_record()
    assert rec["python"].startswith("3.11")
    assert "ultralytics==8.4.184" in rec["packages"]
    assert any(p.startswith("torch==") for p in rec["packages"])
    assert rec["gpu"] is None or isinstance(rec["gpu"], list)


def test_code_snapshot_is_deterministic_and_allowlisted(tmp_path):
    commit = _head()
    sha_a = make_code_snapshot(ROOT, commit, tmp_path / "a.tar")
    sha_b = make_code_snapshot(ROOT, commit, tmp_path / "b.tar")
    assert sha_a == sha_b == sha256_file(tmp_path / "a.tar")
    with tarfile.open(tmp_path / "a.tar") as tf:
        names = tf.getnames()
        manifest = json.loads(tf.extractfile("SNAPSHOT.json").read())
    assert manifest["commit"] == commit
    assert {"training/run.py", "fl/simulate.py", "configs/train/base.yaml"} <= set(names)
    leaked = [n for n in names if n.startswith(("docs/", "tests/", "configs/local")) or ".env" in n]
    assert not leaked
    assert set(manifest["files"]) == set(names) - {"SNAPSHOT.json"}
    with pytest.raises(FileExistsError):
        make_code_snapshot(ROOT, commit, tmp_path / "a.tar")


def test_snapshot_cli_writes_sha256_sidecar(tmp_path, capsys):
    out = tmp_path / "code.tar"
    main(["snapshot", "--repo", str(ROOT), "--commit", "HEAD", "--out", str(out)])
    sha = capsys.readouterr().out.strip()
    assert sha == sha256_file(out)
    assert (tmp_path / "code.tar.sha256").read_text() == f"{sha}  code.tar\n"
    main(["extract", "--tar", str(out), "--sha256", sha, "--dst", str(tmp_path / "code")])
    assert Path(capsys.readouterr().out.strip()) == tmp_path / "code"
    verify_code_dir(out, sha, tmp_path / "code")


def test_extract_and_verify_code(tmp_path):
    tar = tmp_path / "code.tar"
    sha = make_code_snapshot(ROOT, _head(), tar)
    with pytest.raises(CodeIntegrityError):
        extract_code(tar, "0" * 64, tmp_path / "x")
    dst = extract_code(tar, sha, tmp_path / "code")
    assert (dst / "training/__init__.py").is_file()
    assert extract_code(tar, sha, tmp_path / "code") == dst  # 재사용
    verify_code_dir(tar, sha, dst)
    (dst / "training/run.py").write_text("tampered")
    with pytest.raises(CodeIntegrityError):
        verify_code_dir(tar, sha, dst)


@pytest.mark.parametrize("bad", ["../evil.py", "/abs/evil.py", "link", "docs/notes.md", "dup"])
def test_extract_rejects_unsafe_members(tmp_path, bad):
    tar = tmp_path / "bad.tar"
    with tarfile.open(tar, "w") as tf:

        def add(name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        add("SNAPSHOT.json", json.dumps({"commit": "x", "files": {}}).encode())
        if bad == "link":
            ti = tarfile.TarInfo("training/link.py")
            ti.type, ti.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tf.addfile(ti)
        elif bad == "dup":
            add("training/a.py", b"x")
            add("training/a.py", b"y")
        else:
            add(bad, b"x")
    with pytest.raises(CodeIntegrityError):
        extract_code(tar, sha256_file(tar), tmp_path / "out")
    assert not (tmp_path / "evil.py").exists()
    assert not (tmp_path / "out").exists()


def test_record_cost_is_append_only(tmp_path):
    drive = tmp_path / "drive"
    a = record_cost(drive, "r1", "before", 120.5)
    b = record_cost(drive, "r1", "after", 98.25, note="L4")
    assert a != b and a.parent == b.parent == drive / "runs/r1/colab"
    rec = json.loads(b.read_text())
    assert rec["phase"] == "after" and rec["compute_units_remaining"] == 98.25
    assert "사람이 입력" in rec["source"]
    with pytest.raises(ValueError):
        record_cost(drive, "r1", "during", 1.0)


def test_runner_notebook_is_thin_and_clean():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code_cells)
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "training.colab_entry" in text and "drive.mount" in text
    assert "/Users/" not in text and "drive.google.com" not in text
    assert not re.search(r"\b1[A-Za-z0-9_-]{32}\b", text)  # Drive 파일 ID 꼴
    for value in ("CODE_COMMIT", "CODE_SHA256", "SUBSET_ID", "RUN_ID"):
        assert re.search(rf'^{value} = ""', text, re.MULTILINE), value
    assert re.search(r"^DRY_RUN = True", text, re.MULTILINE)
    # 노트북이 넘기는 플래그는 모두 진입점 CLI 가 받는다
    sub = build_parser()._subparsers._group_actions[0].choices
    accepted = {o for p in sub.values() for a in p._actions for o in a.option_strings}
    used = set(re.findall(r'"(--[a-z0-9-]+)"', text))
    assert used and used <= accepted, used - accepted


def test_entry_dry_run_then_resume_on_fake_drive(tmp_path):
    commit = _head()
    drive = tmp_path / "drive/nova508_work"
    (drive / "code").mkdir(parents=True)
    code_sha = make_code_snapshot(ROOT, commit, drive / "code" / f"{commit}.tar")
    make_synthetic_subset(drive / "subsets" / "subset-synth")
    before = _tree_hashes(drive / "subsets")
    vm = tmp_path / "vm"
    code_dir = extract_code(drive / "code" / f"{commit}.tar", code_sha, vm / "code" / commit)
    kw = {
        "drive_work": drive,
        "vm_root": vm,
        "code_dir": code_dir,
        "code_commit": commit,
        "code_sha256": code_sha,
        "subset_id": "subset-synth",
        "configs": ["configs/train/base.yaml", "configs/train/smoke_synthetic.yaml"],
        "overrides": ["arm=local", "local_silo=s1"],
        "run_id": "colab-smoke",
        "approval": None,
        "log_sync_s": 0.2,
    }

    dry = run_entry(**kw, stop_after_round=1)
    assert dry["status"] == "stopped" and dry["rounds_done"] == 1
    assert dry["dry_run"]["round"] == 1
    assert dry["dry_run"]["peak_memory"]["host_rss_peak_bytes"] > 0
    assert dry["code_dir"] == str(code_dir) and dry["data_source"] == "synthetic"
    runs = drive / "runs/colab-smoke"
    colab = runs / "colab"
    assert (runs / "metrics_round_0001.json").is_file()
    assert list(colab.glob("env_*.json"))
    assert list((drive / "runs/_smoke").iterdir())
    # 조각을 이어 붙이면 VM 의 stderr · stdout 파일과 바이트 단위로 같다(조각은 새 이름, 앞 조각 불변)
    assert dry["log_sync_errors"] == []
    for kind, vm_file in (("log", dry["log"]), ("stdout", dry["stdout"])):
        parts = sorted(colab.glob(f"{kind}_*.part????.txt"))
        assert len(parts) == sum(n for b, n in dry["log_parts"].items() if b.startswith(kind))
        assert b"".join(p.read_bytes() for p in parts) == Path(vm_file).read_bytes()
    assert dry["log_parts"][next(b for b in dry["log_parts"] if b.startswith("stdout"))] >= 1

    done = run_entry(**kw, stop_after_round=None)
    assert done["status"] == "complete" and done["rounds_done"] == 2
    assert (runs / "result.json").is_file()
    assert len(list(colab.glob("env_*Z-??????.json"))) == 2
    assert _tree_hashes(drive / "subsets") == before  # Drive 서브셋 원본 불변


@pytest.mark.resource_heavy
def test_entry_fedavg_dry_run_on_fake_drive(tmp_path):
    """FedAvg 경로(fl.simulate 하위 프로세스) round 1 dry-run — Ray 를 띄우므로 통합 게이트 전용."""
    commit = _head()
    drive = tmp_path / "drive/nova508_work"
    (drive / "code").mkdir(parents=True)
    code_sha = make_code_snapshot(ROOT, commit, drive / "code" / f"{commit}.tar")
    make_synthetic_subset(drive / "subsets" / "subset-synth")
    code_dir = extract_code(drive / "code" / f"{commit}.tar", code_sha, tmp_path / "vm/code")
    out = run_entry(
        drive_work=drive,
        vm_root=tmp_path / "vm",
        code_dir=code_dir,
        code_commit=commit,
        code_sha256=code_sha,
        subset_id="subset-synth",
        configs=["configs/train/base.yaml", "configs/train/smoke_synthetic.yaml"],
        overrides=["arm=fedavg"],
        run_id="colab-fed",
        approval=None,
        stop_after_round=1,
    )
    assert out["module"] == "fl.simulate" and out["status"] == "stopped" and out["rounds_done"] == 1
    assert out["dry_run"]["peak_memory"]["ray_rss_sum"]["rss_sum_peak_bytes"] > 0
    assert out["dry_run"]["extra"]["round_wall_seconds"] > 0

"""Reproduce the legacy restore's session failure with the pinned code and no network.

Runs in a subprocess with ``-I`` so the pinned ZIP's ``data`` package cannot collide with
this repository's ``data`` package. Paths come from the untracked configs/local/vlm.yaml;
the test is skipped when those files are absent (e.g. on another machine).
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "configs/local/vlm.yaml"
COLD_SHA = "18b9e84fa75d4cfd6346de8f7794201d8d220a1fbf8307d9edc2f8ae5d19b466"
RUNNER_SHA = "b2d91f658370e42bf86e491c73cef400b87ce650a8cec73ae6879ff26b5a673d"

SCRIPT = r'''
import importlib.util, json, sys
cold, runner_path, root = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, cold)
from data import collect_from_index as cfi
spec = importlib.util.spec_from_file_location("run_072b_readonly", runner_path)
legacy = importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)
sys.path.append(root)
from vlm.session import ReadOnlySession

class Resp:
    status_code = 200
    def json(self): return {"id": "x", "name": "n", "version": "1", "size": "1", "md5Checksum": "0" * 32}

class Raw:
    calls = 0
    def get(self, *a, **k): Raw.calls += 1; return Resp()
    def request(self, method, url, **k): Raw.calls += 1; return Resp()

out = {}
try:
    cfi.HttpDrive(legacy.ReadOnly(Raw()), sleep=lambda s: None).metadata("x")
    out["legacy"] = "passed"
except Exception as error:
    out["legacy"] = [type(error).__name__, isinstance(error, RuntimeError), str(error)]
out["legacy_raw_calls"] = Raw.calls
Raw.calls = 0
out["fixed"] = cfi.HttpDrive(ReadOnlySession(Raw()), sleep=lambda s: None).metadata("x")["id"]
try:
    ReadOnlySession(Raw()).request("POST", "u")
except PermissionError:
    out["fixed_post"] = "PermissionError"
print(json.dumps(out))
'''


def _paths():
    if not LOCAL.exists():
        pytest.skip("configs/local/vlm.yaml absent")
    local = yaml.safe_load(LOCAL.read_text())
    cold, runner = Path(local.get("cold_zip_local", "")), Path(local.get("legacy_runner_py", ""))
    if not (cold.is_file() and runner.is_file()):
        pytest.skip("pinned legacy files absent")
    assert hashlib.sha256(cold.read_bytes()).hexdigest() == COLD_SHA
    assert hashlib.sha256(runner.read_bytes()).hexdigest() == RUNNER_SHA
    return cold, runner


def test_c3_legacy_readonly_wrapper_breaks_httpdrive_and_fixed_wrapper_works():
    cold, runner = _paths()
    done = subprocess.run([sys.executable, "-I", "-c", SCRIPT, str(cold), str(runner), str(ROOT)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.strip().splitlines()[-1])
    # H1: AttributeError on session.request is swallowed as a transport error, retried, then CollectStop.
    assert out["legacy"] == ["CollectStop", True, "retries_exhausted:transport:AttributeError"]
    assert out["legacy_raw_calls"] == 0
    assert out["fixed"] == "x" and out["fixed_post"] == "PermissionError"


ATTR_SCRIPT = r'''
import json, sys, tempfile
from pathlib import Path
root, cold = sys.argv[1], sys.argv[2]
sys.path.append(root)
from vlm import c4
body = Path(cold).read_bytes()
c4.verify_code_zip(body, expected_sha=sys.argv[3], restorer_sha=sys.argv[4])
modules = c4.import_pinned(body, Path(tempfile.mkdtemp()))
need = {"cold_restore_visual": ["restore_visual", "_snapshot", "_proof_payload", "flaking_inventory",
                                "COLLECTION_FOLDER", "COLLECTION_PLAN_SHA"],
        "deepseek_visual_mixed_7000": ["_ledger"],
        "old607_launcher": ["_control", "_checkpoint", "_canonical_initial", "OLD_PLAN", "V1", "V2", "INITIAL", "FOLDER"],
        "prepare_visual_inventory": ["_row", "build_visual_inventory", "a_checkpoint_receipt_loader"],
        "cfi": ["HttpDrive", "read_part_meta"]}
missing = [m + "." + a for m, attrs in need.items() for a in attrs if not hasattr(modules[m], a)]
if not hasattr(modules["cold_restore_visual"].flaking_inventory, "build_flaking_visual_inventory"):
    missing.append("flaking_inventory.build_flaking_visual_inventory")
print(json.dumps({"missing": missing, "modules": sorted(modules)}))
'''


def test_pinned_code_imports_and_exposes_attributes_used_by_c4():
    cold, _runner = _paths()
    done = subprocess.run([sys.executable, "-I", "-c", ATTR_SCRIPT, str(ROOT), str(cold), COLD_SHA,
                           "ad7fd269fc411c24d8dbc251a837937f735ad40ab622c13e5d51cb1bf7961ff5"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["missing"] == []


CONTROL_SCRIPT = r'''
import gzip, hashlib, io, json, sys
root, cold, plan_path = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, cold)
import old607_launcher as old
sys.path.append(root)
from vlm.session import ReadOnlySession
payload = open(plan_path, "rb").read()
ident, size, digest = old.OLD_PLAN
meta = {"id": ident, "name": "plan.json", "size": str(size), "version": "7",
        "md5Checksum": hashlib.md5(payload).hexdigest()}

class Raw:
    def __init__(self, body): self.buf = io.BytesIO(body)
    def read(self, n=-1): return self.buf.read(n)

class Resp:
    def __init__(self, identity):
        self.status_code = 200
        self.body = payload if identity else gzip.compress(payload)
        self.headers = {} if identity else {"Content-Encoding": "gzip"}
        self.raw = Raw(self.body)
    def __enter__(self): return self
    def __exit__(self, *a): pass

class Session:  # behaves like Drive behind requests' default Accept-Encoding: gzip, deflate
    def request(self, method, url, **kw):
        headers = kw.get("headers") or {}
        return Resp(headers.get("Accept-Encoding") == "identity")
    def get(self, url, **kw): return self.request("GET", url, **kw)

class Drive:
    def metadata(self, identifier): return dict(meta)

out = {"pin_matches_local_copy": hashlib.sha256(payload).hexdigest() == digest and len(payload) == size}
for label, session in (("default", ReadOnlySession(Session())), ("identity", ReadOnlySession(Session(), identity_encoding=True))):
    try:
        out[label] = "ok:%d" % len(old._control(session, Drive(), old.OLD_PLAN))
    except Exception as error:
        out[label] = [type(error).__name__, str(error)]
print(json.dumps(out))
'''


def test_c4r2_control_pin_fails_on_gzip_and_passes_with_identity():
    cold, _runner = _paths()
    local = yaml.safe_load(LOCAL.read_text())
    plan = Path(local.get("legacy_old_plan_json", ""))
    if not plan.is_file():
        pytest.skip("legacy old plan copy absent")
    done = subprocess.run([sys.executable, "-I", "-c", CONTROL_SCRIPT, str(ROOT), str(cold), str(plan)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["pin_matches_local_copy"] is True
    assert out["default"] == ["ValueError", "Control payload or stable metadata pin differs"]
    assert out["identity"] == "ok:200097"

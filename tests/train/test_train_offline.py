"""오프라인 고정 · 승인 사전학습 가중치 로드(실행 조건, D14 #9)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from training import model as tm
from training.config import LossCfg
from training.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[2]
REAL = Path.home() / "nova508_data/weights/yolo11n.pt"
REAL_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"

# 외부 연결 시도를 세고 실패시킨다(DNS 포함). 끝에 시도 수를 출력한다.
GUARD = """
import socket, sys
calls = []
def deny(*a, **k):
    calls.append(a[:1])
    raise OSError("network blocked")
socket.getaddrinfo = deny
socket.create_connection = deny
socket.socket.connect = lambda self, addr: deny(addr)
"""


def _py(code: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "YOLO_OFFLINE"}
    return subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_import_refuses_when_ultralytics_was_imported_online():
    code = """
import socket
socket.getaddrinfo = lambda *a, **k: [("ok",)]  # DNS 성공처럼 보이게 → ONLINE=True
import ultralytics.utils
assert ultralytics.utils.ONLINE
try:
    import training.model
except Exception as e:
    print(type(e).__name__)
"""
    out = _py(code)
    assert out.stdout.strip() == "OfflineError", out.stderr


def test_model_build_amp_check_and_pretrained_load_make_no_network_calls():
    load = f"tm.transfer_backbone(m, Path({str(REAL)!r}), {REAL_SHA!r})" if REAL.is_file() else ""
    code = (
        GUARD
        + f"""
from pathlib import Path
from training import model as tm
from training.config import LossCfg
from ultralytics.utils import checks
from ultralytics.engine import trainer
m = tm.build_model("yolo11n", 1, LossCfg(), 1)
{load}
assert checks.check_amp(m) is False and trainer.check_amp is tm.amp_without_download
info = tm.runtime_info()
assert info["check_amp_offline"] and not info["ultralytics_online_flag"]
print("calls", len(calls))
"""
    )
    out = _py(code)
    assert out.stdout.strip().endswith("calls 0"), out.stderr


def _fake_checkpoint(tmp_path, arch="yolo11n", name="fake.pt"):
    torch.manual_seed(1)
    src = tm.DetectionModel(tm.ARCH_YAML[arch], nc=80, verbose=False).half()
    path = tmp_path / name
    torch.save({"model": src, "ema": None, "epoch": -1}, path)
    return path, sha256_file(path), src


def test_approved_checkpoint_is_converted_and_backbone_transferred(tmp_path, monkeypatch):
    path, sha, src = _fake_checkpoint(tmp_path)
    monkeypatch.setitem(tm.APPROVED_PRETRAINED, sha, ("yolo11n", path.stat().st_size))
    torch.manual_seed(0)
    model = tm.build_model("yolo11n", 1, LossCfg(), 1)
    head_before = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("model.23.")}
    info = tm.transfer_backbone(model, path, sha)
    assert info["source_format"] == "ultralytics_checkpoint" and info["head_prefix"] == "model.23."
    sd, ref = model.state_dict(), src.float().state_dict()
    body = [k for k in sd if not k.startswith("model.23.")]
    assert info["transferred"] == len(body) > 0
    assert all(torch.equal(sd[k], ref[k].to(sd[k].dtype)) for k in body)
    assert all(torch.equal(sd[k], v) for k, v in head_before.items())  # head 는 시드 초기값 그대로


def test_unapproved_or_tampered_or_wrong_arch_checkpoint_is_refused(tmp_path, monkeypatch):
    path, sha, _ = _fake_checkpoint(tmp_path)
    model = tm.build_model("yolo11n", 1, LossCfg(), 1)
    with pytest.raises(Exception, match="Weights only load failed|weights_only"):
        tm.transfer_backbone(model, path, sha)  # 승인 목록 밖 pickle → 신뢰 로드 안 함
    monkeypatch.setitem(tm.APPROVED_PRETRAINED, sha, ("yolo11n", path.stat().st_size + 1))
    with pytest.raises(ValueError, match="바이트 수"):
        tm.transfer_backbone(model, path, sha)
    with pytest.raises(ValueError, match="해시 불일치"):
        tm.transfer_backbone(model, path, "0" * 64)
    other, other_sha, _ = _fake_checkpoint(tmp_path, "yolo26n", "other.pt")
    monkeypatch.setitem(tm.APPROVED_PRETRAINED, other_sha, ("yolo11n", other.stat().st_size))
    with pytest.raises(ValueError, match="arch"):
        tm.transfer_backbone(model, other, other_sha)


@pytest.mark.skipif(not REAL.is_file(), reason="승인 가중치 파일이 이 기기에 없다")
def test_real_yolo11n_matches_approval_record():
    assert tm.APPROVED_PRETRAINED[REAL_SHA] == ("yolo11n", REAL.stat().st_size)
    assert sha256_file(REAL) == REAL_SHA
    torch.manual_seed(0)
    model = tm.build_model("yolo11n", 1, LossCfg(), 1)
    info = tm.transfer_backbone(model, REAL, REAL_SHA)
    assert (info["transferred"], info["head_reinitialized"]) == (378, 121)

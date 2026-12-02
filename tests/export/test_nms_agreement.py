import hashlib
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from mobile.tools import nms_agreement as gate


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    model = b"model fixture"
    sha = hashlib.sha256(model).hexdigest()
    monkeypatch.setattr(gate, "MODEL_SHA", sha)
    apk = tmp_path / "demo.apk"
    with ZipFile(apk, "w") as z:
        z.writestr("assets/embedded-model/yolo11s_640_fp16.tflite", model)
    numeric = b"numeric fixture\n"
    (tmp_path / "numeric.jsonl").write_bytes(numeric)
    policy = {"score": .2, "iou": .5, "mode": "aware", "max_det": 300}
    cases = [{"id": i, "dets": [[0, 0, .5, 0., 0., 2., 2.]]} for i in range(50)]
    doc = {"model_sha256": sha, "numeric_sha256": hashlib.sha256(numeric).hexdigest(),
           "policy": policy, "version": "v", "rows": cases}
    (tmp_path / "expected.json").write_text(json.dumps(doc))
    args = SimpleNamespace(bundle=tmp_path, apk=apk, device_output=tmp_path / "response", commit="rev")
    return args, [{"policy": policy, "version": "v", "commit": "rev"}, *cases]


def write(args, rows):
    args.device_output.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_verified_rows(inputs):
    args, rows = inputs
    write(args, rows)
    gate.check(args)


@pytest.mark.parametrize("change", ["mode", "commit", "version", "missing", "duplicate", "class", "score", "xy", "input"])
def test_rejects_mismatched_evidence(inputs, change):
    args, rows = inputs
    if change == "mode":
        rows[0]["policy"]["mode"] = "agnostic"
    elif change in {"commit", "version"}:
        rows[0][change] = "wrong"
    elif change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[2]["id"] = rows[1]["id"]
    elif change == "input":
        (args.bundle / "numeric.jsonl").write_text("replaced")
    else:
        index = {"class": 1, "score": 2, "xy": 3}[change]
        rows[1]["dets"][0][index] += 1
    write(args, rows)
    with pytest.raises(ValueError):
        gate.check(args)

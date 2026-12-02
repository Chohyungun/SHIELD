# First finish the validation checks on the existing models. For FedAvg g, check
# lower NMS thresholds, 960-pixel input and late-round weight averaging. For pooled
# g and k, check lower NMS thresholds. Before running this cell, confirm that the
# project lead has recorded approval for this comparison.
# Run after the fourth code cell in ../e02-training/fedavg-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
# This sweep reads the completed validation run for the variant named below.
import hashlib, json, subprocess, sys, tarfile
from tempfile import TemporaryDirectory

C = {
    "code_commit": "1f4d5ffc92ac909b8019fef69a1511820c050baa",
    "code_sha256": "29ab9479a798771f98266941ce1654527510c466bb3a22517829ca7c34b505e6",
    "family": "demo_interim_fedavg",
    "run_tag": "gbox10",
}


def _decimal(value):
    return "null" if value is None else f"{value:.3f}"


def _sweep():
    used = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        ).split()[0]
    )
    if used >= 2000:
        return "GPU memory still in use (MiB) %d" % used
    tar_c = work / "code" / (C["code_commit"] + ".tar")
    code_c = vm / "code" / C["code_commit"]
    if hashlib.sha256(tar_c.read_bytes()).hexdigest() != C["code_sha256"]:
        return "snapshot sha differs"
    with TemporaryDirectory(dir=vm) as boot:
        with tarfile.open(tar_c) as archive:
            archive.extractall(boot, filter="data")
        sys.path.insert(0, boot)
        try:
            from training.colab_entry import extract_code, verify_code_dir

            if not code_c.exists():
                extract_code(tar_c, C["code_sha256"], code_c)
            verify_code_dir(tar_c, C["code_sha256"], code_c)
        finally:
            sys.path.remove(boot)
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.e02v2_demo_sweep",
            "--work",
            str(work),
            "--vm",
            str(vm),
            "--code",
            str(code_c),
            "--family",
            C["family"],
            "--run-tag",
            C["run_tag"],
        ],
        cwd=code_c,
        env=environment,
        capture_output=True,
        text=True,
        timeout=2400,
    )
    if r.returncode != 0:
        tail = " / ".join((r.stderr or "").replace(str(work), "<work>").strip().splitlines()[-4:])
        return "exit %d: %s" % (r.returncode, tail[-600:])
    p = work / "e02v2" / C["family"] / C["run_tag"] / "confidence_sweep_val.json"
    d = json.loads(p.read_text())
    lines = [f"SWEEP FILE {hashlib.sha256(p.read_bytes()).hexdigest()} {p.stat().st_size}"]
    for k, w in d["weights"].items():
        lines.append(f"SWEEP {k} target_conf {w['highest_confidence_at_target']}")
        for row in w["rows"]:
            b, l, ph = row["primary"]["boxes"], row["diagnostic_iou_0_30"]["boxes"], row["photo"]
            keys = ",".join(
                f"{key}={round(value, 4) if isinstance(value, float) else value}"
                for key, value in ph.items()
                if not isinstance(value, (dict, list))
            )
            lines.append(
                f"SWEEP {k} conf {row['confidence']:.2f} R {_decimal(b['recall'])} "
                f"P {_decimal(b['precision'])} tp/fp/fn {b['tp']}/{b['fp']}/{b['fn']} "
                f"| iou0.3 R {_decimal(l['recall'])} tp {l['tp']} "
                f"| photo any-match {row['primary']['defect_photo_any_match_rate']} "
                f"any-det {ph.get('defect_photo_any_detection_rate')} | keys {keys}"
            )

    def f1(row):
        counts = row["primary"]["boxes"]
        denom = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        return 2 * counts["tp"] / denom if denom else 0.0

    raw = d["weights"]["raw"]["rows"]
    fixed = next(row for row in raw if row["confidence"] == 0.25)
    best = max(raw, key=lambda row: (f1(row), row["confidence"]))
    lines.append(f"SWEEP_RAW_F1_FIXED {C['run_tag']} {f1(fixed):.6f}")
    lines.append(f"SWEEP_RAW_F1_MAX {C['run_tag']} {f1(best):.6f} conf {best['confidence']:.2f}")
    print("\n".join(lines), flush=True)
    return None


try:
    _err = _sweep()
except Exception as exc:  # 대기열의 다음 칸(학습)을 끊지 않는다
    root = str(globals().get("work", "/content/drive/MyDrive"))
    message = " ".join(str(exc).replace(root, "<work>").splitlines())
    _err = f"{type(exc).__name__}: {message[-400:]}"
if _err:
    message = " ".join(_err.splitlines())
    print(f"SWEEP_ERR {C['family']} {C['run_tag']} | {message}", flush=True)
else:
    print(f"SWEEP_DONE {C['family']} {C['run_tag']}", flush=True)

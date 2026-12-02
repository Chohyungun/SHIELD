# Run after the fourth code cell in ../e02-training/fedavg-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder, vm to local scratch storage,
# and environment to the variables passed to worker processes.
import hashlib, json, subprocess, sys, tarfile
from tempfile import TemporaryDirectory

C = {"code_commit": "a30cc8bcf8c853bce79c1a27e1c254f2b6203eab",
     "code_sha256": "d0125af42923dc28b290ba6dd51091a94df0e97c8e06b14a3d6699c14616100f",
     "family": "demo_interim_fedavg", "run_tag": "g"}


def _sweep():
    used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])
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
    print("SWEEP_START", C["family"], C["run_tag"], flush=True)
    r = subprocess.run([sys.executable, "-m", "training.e02v2_demo_sweep", "--work", str(work), "--vm", str(vm),
                        "--code", str(code_c), "--family", C["family"], "--run-tag", C["run_tag"]],
                       cwd=code_c, env=environment, capture_output=True, text=True, timeout=2400)
    if r.returncode != 0:
        tail = " / ".join((r.stderr or "").replace(str(work), "<work>").strip().splitlines()[-4:])
        return "exit %d: %s" % (r.returncode, tail[-600:])
    p = work / "e02v2" / C["family"] / C["run_tag"] / "confidence_sweep_val.json"
    d = json.loads(p.read_text())
    print("SWEEP FILE", hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_size)
    for k, w in d["weights"].items():
        print("SWEEP", k, "target_conf", w["highest_confidence_at_target"])
        for row in w["rows"]:
            b, l, ph = row["primary"]["boxes"], row["diagnostic_iou_0_30"]["boxes"], row["photo"]
            print("SWEEP", k, "conf %.2f" % row["confidence"],
                  "R %.3f P %.3f tp/fp/fn %d/%d/%d" % (b["recall"] or 0, b["precision"] or 0, b["tp"], b["fp"], b["fn"]),
                  "| iou0.3 R %.3f tp %d" % (l["recall"] or 0, l["tp"]),
                  "| photo any-match %s" % row["primary"]["defect_photo_any_match_rate"],
                  "any-det %s" % ph.get("defect_photo_any_detection_rate"),
                  "| keys", ",".join("%s=%s" % (kk, round(vv, 4) if isinstance(vv, float) else vv)
                                     for kk, vv in ph.items() if not isinstance(vv, (dict, list))))
    return None


try:
    _err = _sweep()
except Exception as exc:  # 대기열의 다음 칸(학습)을 끊지 않는다
    _err = "%s: %s" % (type(exc).__name__, str(exc).replace(str(globals().get("work", "/content/drive/MyDrive")), "<work>")[-400:])
print(("SWEEP_ERR %s %s | %s" % (C["family"], C["run_tag"], _err)) if _err else ("SWEEP_DONE %s %s" % (C["family"], C["run_tag"])))

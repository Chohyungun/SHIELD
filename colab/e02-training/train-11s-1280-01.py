# Run after the fourth code cell in pooled-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder.
import json
r = json.loads((work / "e02v2" / "demo_interim" / "b" / "val_report.json").read_bytes())
for kind in ("raw", "ema"):
    for view in ("val", "scratch"):
        for t, o in r["by_checkpoint"][kind][view]["operating"].items():
            print("SUM B", kind, view, t, {n: f"{b['tp']}/{b['gt']}" for n, b in o["size_640"]["all"].items()})
e = r["scratch_same_val"]["e01_fedavg_seed0"]
if e:
    for t, o in e["operating"].items():
        print("SUM B e01 scratch", t, {n: f"{b['tp']}/{b['gt']}" for n, b in o["size_640"]["all"].items()})
print("SUM_DONE bins")

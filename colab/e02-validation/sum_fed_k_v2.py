# Run after the fourth code cell in ../e02-training/fedavg-11s-640.ipynb, in the same runtime.
# It sets work to the mounted project folder.
import io
import json
from contextlib import redirect_stdout
FAMILY = "demo_interim_fedavg"
TAG = "k"
def _r(x, n=3):
    return None if x is None else round(x, n)
def _report():
    r = json.loads((out / "val_report.json").read_bytes())
    print("SUM", FAMILY, TAG, "sel", r["selected_checkpoint"], "done", r.get("rounds_done", r.get("epochs_done")),
          "planned", r.get("rounds_planned", r.get("epochs_planned")), "wall_h", _r(r["wall_seconds"] / 3600, 2), "prec", r.get("precision"), "gpu", r.get("gpu_class"))
    for kind in ("raw", "ema"):
        for view in ("val", "scratch"):
            s = r["by_checkpoint"][kind][view]
            ops = " ".join(f"{t}:{o['tp']}/{o['fp']}/{o['fn']}" for t, o in s["operating"].items())
            print("SUM R", kind, view, "map50", _r(s["map50"], 4), "cls", [_r(x, 4) for x in s["map50_per_class"]],
                  "sel", s["selected_conf"], "tp/fp/fn", ops)
    e = r["scratch_same_val"]["e01_fedavg_seed0"]
    if e:
        ops = " ".join(f"{t}:{o['tp']}/{o['fp']}/{o['fn']}" for t, o in e["operating"].items())
        print("SUM R e01 scratch map50", _r(e["map50"], 4), "sel", e["selected_conf"], "tp/fp/fn", ops)
    else:
        print("SUM R e01 missing", r["scratch_same_val"].get("e01_missing_reason"))
    c = r.get("first_epoch_comparison")
    if c:
        print("SUM AMP speedup_second_epoch", _r(c.get("speedup_second_epoch"), 3))
def _nonfinite():
    name = "rounds.jsonl" if FAMILY.endswith("fedavg") else "epochs.jsonl"
    total = steps = other = 0
    for line in (out / name).read_text().splitlines():
        row = json.loads(line)
        if "clients" in row:
            rows = [e for h in row["clients"].values() for e in h]
        elif row.get("phase") in (None, "training"):
            rows = [row]
        else:
            other += (row.get("training") or {}).get("optimizer_steps", 0)
            continue
        for e in rows:
            t = e.get("training") or {}
            total += t.get("skipped_nonfinite_steps", 0)
            steps += t.get("optimizer_steps", 0)
    print("SUM NONFINITE skipped", total, "optimizer_steps", steps, "comparison_rows_steps", other)
def _line(name, t):
    for conf, ph in sorted(t["photo"].items(), key=lambda kv: float(kv[0])):
        cats = " ".join(
            f"{c[:3]} P{_r(v['boxes'][conf]['precision'])} R{_r(v['boxes'][conf]['recall'])} "
            f"{v['boxes'][conf]['tp']}/{v['boxes'][conf]['fp']}/{v['boxes'][conf]['fn']} sR{_r(v['boxes'][conf]['small_recall_640'])}"
            for c, v in t["by_category"].items())
        n = ph["counts"]
        print("SUM D", name, "conf", conf, "|", cats, "| photo match", _r(ph["action_match_rate"]),
              "defect match", _r(ph["defect_photo_match_rate"]), "missed", _r(ph["defect_photo_missed_rate"]),
              "extra", _r(ph["defect_photo_extra_rate"]), "normal alarm", _r(ph["normal_photo_alarm_rate"]),
              "n", n.get("defect_photos"), n.get("normal_photos"))
def _diag():
    d = json.loads((out / "diagnosis_val.json").read_bytes())
    print("SUM D val_images", d["val_images"], "arch", d.get("arch"), d.get("input_wh"))
    for kind, m in d["models"].items():
        if kind == "e01_fedavg_seed0":
            for view in ("all_categories", "scratch_only_labels"):
                t = m[view]
                print("SUM D e01", view, "map50", _r(t["map50"], 4), "ap50", {c: _r(v["ap50"], 4) for c, v in t["by_category"].items()})
                _line("e01/" + view[:3], t)
            continue
        print("SUM D", kind, "map50", _r(m["map50"], 4), "map50_95", _r(m["map50_95"], 4),
              "ap50", {c: _r(v["ap50"], 4) for c, v in m["by_category"].items()}, "sel", m["selected_conf"])
        _line(kind, m)
        if "scratch_only_labels" in m:
            _line(kind + "/scr", m["scratch_only_labels"])
def _curve():
    name = "rounds.jsonl" if FAMILY.endswith("fedavg") else "epochs.jsonl"
    pts = []
    for line in (out / name).read_text().splitlines():
        row = json.loads(line)
        vals = {k: v for k, v in row.items() if k.endswith("val_map50") and v is not None}
        if vals:
            pts.append(f"{row.get('round', row.get('epoch'))}:" + "/".join(f"{k[:3]}={_r(v)}" for k, v in sorted(vals.items())))
    print("SUM C", " ".join(pts))
def _bins():
    r = json.loads((out / "val_report.json").read_bytes())
    print("SUM M mosaic", r.get("mosaic"), "off", r.get("mosaic_off_epochs"), "input", r.get("input_wh"), "arch", r.get("arch"))
    for kind in ("raw", "ema"):
        for t, o in r["by_checkpoint"][kind]["scratch"]["operating"].items():
            print("SUM B", kind, "scratch", t, {n: f"{b['tp']}/{b['gt']}" for n, b in o["size_640"]["all"].items()})
_failed = []
_root = str(globals().get("work", "/content/drive/MyDrive"))
try:
    out = work / "e02v2" / FAMILY / TAG
except Exception as exc:
    _failed.append("setup")
    print(f"SUM_ERR {FAMILY} {TAG} setup {type(exc).__name__}", flush=True)
else:
    for _section in (_report, _nonfinite, _diag, _curve, _bins):
        _buf = io.StringIO()
        try:
            with redirect_stdout(_buf):
                _section()
        except Exception as exc:
            _failed.append(_section.__name__)
            _msg = " ".join(str(exc).replace(_root, "<work>").splitlines())
            print(_buf.getvalue(), end="")
            print(f"SUM_ERR {FAMILY} {TAG} {_section.__name__} {type(exc).__name__}: {_msg[-300:]}", flush=True)
        else:
            print(_buf.getvalue(), end="")
print("SUM_PARTIAL" if _failed else "SUM_DONE", FAMILY, TAG, *_failed, flush=True)

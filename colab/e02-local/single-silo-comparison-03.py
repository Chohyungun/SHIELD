# Queue sweeps after training. Skip any Local run that is missing or failed.
import os


def local_run_print_scores(tag, scope, scores):
    fixed, best = scores["fixed_025"], scores["grid_max"]
    print(
        f"SWEEP_RAW {tag} {scope} fixed=0.25 "
        f"tp/fp/fn={fixed['tp']}/{fixed['fp']}/{fixed['fn']} f1={fixed['f1']:.6f} "
        f"max_conf={best['confidence']:.2f} max_f1={best['f1']:.6f} "
        f"max_tp/fp/fn={best['tp']}/{best['fp']}/{best['fn']}",
        flush=True,
    )


def local_run_sweep():
    work_root, vm_root, code_dir, _ = LOCAL_RUN
    for silo in LOCAL_RUN_SILOS:
        tag = f"local_{silo}"
        try:
            output, report, report_sha = local_run_read_complete(silo)
            path = output / "confidence_sweep_val.json"
            if not os.path.lexists(path):
                local_run_call(
                    "training.e02v2_demo_sweep",
                    "--work",
                    work_root,
                    "--vm",
                    vm_root,
                    "--code",
                    code_dir,
                    "--family",
                    LOCAL_RUN_FAMILY,
                    "--run-tag",
                    tag,
                    timeout=2400,
                )
            payload = path.read_bytes()
            sweep = json.loads(payload)
            if (
                sweep["val_report_sha256"] != report_sha
                or sweep["weights"]["raw"]["checkpoint_sha256"]
                != report["checkpoints"]["raw"]["sha256"]
                or sweep["val_images"] != 691
            ):
                raise ValueError("Local sweep report or raw/val pin differs")
            local_run_print_scores(tag, "all", sweep["raw_summary"])
            for val_silo, scores in sweep["raw_by_val_silo"].items():
                local_run_print_scores(tag, val_silo, scores)
            print(f"SWEEP_DONE {LOCAL_RUN_FAMILY} {tag} sha256={local_run_sha(payload)}", flush=True)
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
            print(
                f"SWEEP_ERR {LOCAL_RUN_FAMILY} {tag} {type(exc).__name__}: {local_run_error(exc)}", flush=True
            )
    print("LOCAL_SWEEP_QUEUE_DONE", flush=True)


if LOCAL_RUN is None:
    raise RuntimeError("Run the LOCAL_RUN setup cell successfully first")
local_run_sweep()

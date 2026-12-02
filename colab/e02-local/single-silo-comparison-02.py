# After LOCAL_SETUP_DONE, run these jobs in order on the same L4.


def local_run_train():
    work_root, vm_root, code_dir, _ = LOCAL_RUN
    time_limit_hours = 4.0
    module = "training.e02v2_demo_fedavg"
    results = {}
    for silo in LOCAL_RUN_SILOS:
        tag = f"local_{silo}"
        arguments = [
            "--work",
            work_root,
            "--vm",
            vm_root,
            "--code",
            code_dir,
            "--commit",
            LOCAL_RUN_COMMIT,
            "--run-tag",
            tag,
            "--silos",
            silo,
            "--time-limit-hours",
            time_limit_hours,
            "--num-workers",
            8,
            "--arch",
            "yolo11s",
            "--imgsz",
            640,
            "--precision",
            "amp_bf16",
            "--mosaic",
            1.0,
            "--mosaic-off-epochs",
            40,
            "--seed",
            0,
        ]
        try:
            try:
                _, report, digest = local_run_read_complete(silo)
            except FileNotFoundError:
                local_run_call(module, "plan", *arguments, timeout=180)
                local_run_call(
                    "training.e02v2_weights",
                    "fetch",
                    "--arch",
                    "yolo11s",
                    "--vm-root",
                    vm_root,
                    "--work",
                    work_root,
                    timeout=900,
                )
                print(f"DEMO_START local {tag} yolo11s 640 amp_bf16 off=40 seed=0", flush=True)
                local_run_call(module, "run", *arguments, timeout=time_limit_hours * 3600)
                _, report, digest = local_run_read_complete(silo)
            print(
                f"DEMO_DONE local {tag} round={report['rounds_done']} sha256={digest} "
                f"wall_seconds={report['wall_seconds']:.1f} "
                f"training={report['training_total']} peak={report['training_peak_memory']}",
                flush=True,
            )
            results[tag] = "done"
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
            print(f"DEMO_ERR local {tag} {type(exc).__name__}: {local_run_error(exc)}", flush=True)
            results[tag] = "failed"
    print(f"LOCAL_TRAIN_QUEUE_DONE {results}", flush=True)


if LOCAL_RUN is None:
    raise RuntimeError("Run the LOCAL_RUN setup cell successfully first")
local_run_train()

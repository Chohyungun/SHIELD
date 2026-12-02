"""Run one fixed E02 Colab job with Drive approvals and status reporting."""

from __future__ import annotations

import json
import os
import secrets
import time
from datetime import UTC, datetime

from training.checkpoint import round_metrics_name
from training.colab_entry import env_record, fetch_weights, run_entry
from training.config import load_config
from training.e02_colab import redact_mount, shared_stop_marker, validate_training_session
from training.e02_subset import SCHEMA, assemble
from training.hashing import pretty_json_bytes, sha256_file
from training.importer import _read_rows, subset_manifest
from training.paths import load_approval
from training.store import find_complete, publish_bytes

V2 = "e02_v2_20261129a"
R0 = "e02_r0_20261129a"
# Parallel training is approved separately after the one-round pooled pilot.
G3_GO = "e02_g3_go_20261129a.json"
ASSEMBLY_REPORT = "assembly_20261129a.json"
PILOT_REPORT = "g3_pilot_20261129a.json"
STATUS_SCHEMA = "nova508.e02.colab_status/v1"
APPROVAL_TIMEOUT_S = 90 * 60


def wait_for_approvals(
    work,
    expected,
    *,
    timeout_s=APPROVAL_TIMEOUT_S,
    poll_s=15,
    clock=time.monotonic,
    sleep=time.sleep,
):
    """Validate each approval as it appears, using a single deadline for the pair."""
    if timeout_s < 0 or poll_s <= 0:
        raise ValueError("Invalid approval wait interval")
    pending = dict(expected)
    found = {}
    deadline = clock() + timeout_s
    while pending:
        for name, complete in tuple(pending.items()):
            path = work / "approvals" / f"{name}.json"
            if not path.is_file():
                continue
            approval = load_approval(path)
            if approval.subset_id != name or approval.complete_sha256 != complete:
                raise ValueError(f"Approval identity differs from assembled subset: {name}")
            found[name] = path
            del pending[name]
        if pending:
            remaining = deadline - clock()
            if remaining <= 0:
                raise TimeoutError("E02 approval wait expired: " + ", ".join(sorted(pending)))
            sleep(min(remaining, poll_s))
            if clock() > deadline:
                raise TimeoutError("E02 approval wait expired: " + ", ".join(sorted(pending)))
    return found


def require_g3(work, campaign, code_commit):
    """Read the post-pilot approval for parallel training; check its campaign and source revision."""
    path = work / "approvals" / G3_GO
    if not path.is_file():
        raise ValueError("G3 approval file is missing")
    raw = json.loads(path.read_bytes())
    if not isinstance(raw, dict) or (raw.get("campaign"), raw.get("code_commit")) != (
        campaign,
        code_commit,
    ):
        # The approval must name this job’s campaign and the same code archive revision.
        raise ValueError("G3 approval campaign or code commit differs")
    return path


def _utc():
    return datetime.now(UTC).isoformat(timespec="seconds")


class RoundStatus:
    def __init__(
        self,
        work,
        run_id,
        campaign,
        code_commit,
        phase,
        gpu,
        *,
        namespace="e02",
        rounds=20,
        gpu_class=None,
    ):
        self.directory = work / namespace / "status"
        self.path = self.directory / f"{run_id}.json"
        self.metrics = (work if namespace == "e02" else work / namespace) / "runs" / run_id
        self.rounds = rounds
        self.clock = time.monotonic
        self.started = self.clock()
        self.round = 0
        self.values = {
            "schema": STATUS_SCHEMA,
            "run_id": run_id,
            "campaign": campaign,
            "code_commit": code_commit,
            "phase": phase,
            "gpu": gpu,
            "round": 0,
            "epoch": 0,
            "round_wall_seconds": None,
            "epoch_train_seconds": None,
            "peak_memory": None,
            "val": None,
        }
        if gpu_class is not None:
            self.values.update(gpu_class=gpu_class, runtime_gpu=gpu, runtime_gpu_class=gpu_class)
        if self.path.is_file():
            old = json.loads(self.path.read_bytes())
            if namespace != "e02" and (
                old.get("run_id"),
                old.get("code_commit"),
            ) != (run_id, code_commit):
                raise ValueError("Status belongs to another run or code snapshot")
            round_number = old.get("round", 0)
            if (
                old.get("code_commit") == code_commit
                and old.get("run_id") == run_id
                and isinstance(round_number, int)
                and 1 <= round_number <= rounds
            ):
                posted = find_complete(self.metrics, round_metrics_name(round_number))
                if posted is not None and posted.sha256 == old.get("metrics_sha256"):
                    self._read_round(posted, round_number)
                    self.round = round_number

    def write(self, state, **details):
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.directory / f".{self.path.name}.{secrets.token_hex(6)}.tmp"
        report = {
            **self.values,
            **details,
            "state": state,
            "time_utc": _utc(),
            "elapsed_seconds": self.clock() - self.started,
        }
        with tmp.open("xb") as file:
            file.write(pretty_json_bytes(report))
        # Only this run's mutable status file is replaced. Other Drive outputs are append-only.
        os.replace(tmp, self.path)

    def _read_round(self, posted, number):
        obj = json.loads(posted.path.read_bytes())
        if (obj["run_id"], obj["round"]) != (self.values["run_id"], number):
            raise ValueError("Round metrics identify a different run or round")
        self.values.update(
            round=number,
            epoch=obj["epochs_done"],
            round_time_utc=obj["time_utc"],
            round_wall_seconds=obj["extra"].get("round_wall_seconds"),
            epoch_train_seconds=obj["extra"].get("epoch_train_seconds"),
            peak_memory=obj["peak_memory"],
            val=obj["val"],
            metrics_sha256=posted.sha256,
        )
        if "gpu_class" in self.values:
            extra = obj["extra"]
            self.values.update(
                gpu=extra.get("gpu", self.values["gpu"]),
                gpu_class=extra.get("gpu_class", self.values["gpu_class"]),
                gpu_change_on_resume=extra.get("gpu_change_on_resume"),
                active_train_images=extra.get("n_train"),
                optimizer_steps=extra.get("round_optimizer_steps"),
                logical_model_bytes=extra.get("logical_model_bytes"),
            )

    def sync(self, *, strict=True):
        try:
            self._sync_rounds()
        except (OSError, ValueError, KeyError, TypeError):
            if strict:
                raise

    def _sync_rounds(self):
        while self.round < self.rounds:
            number = self.round + 1
            posted = find_complete(self.metrics, round_metrics_name(number))
            if posted is None:
                break
            self._read_round(posted, number)
            self.write("running")
            self.round = number


def _assembly_identity(report, code_commit, inputs_sha256):
    if (report["code_commit"], report["inputs_sha256"]) != (code_commit, inputs_sha256):
        raise ValueError("Assembly report belongs to different approved code or inputs")
    return {report[tag]["name"]: report[tag]["complete"] for tag in ("v2", "r0")}


def _assembly_report(work, e01, raw_dir, inputs, inputs_sha256, approval, code_commit, status):
    status.write("assembling")
    existing = find_complete(status.directory, ASSEMBLY_REPORT)
    if existing is not None:
        return json.loads(existing.path.read_bytes())

    subsets = work / "subsets"
    v2, r0 = subsets / V2, subsets / R0
    if v2.exists() or r0.exists():
        # A retry may find both sealed outputs even if the status upload was interrupted.
        # An incomplete result keeps its directories for inspection.
        report = {}
        base_complete = (e01 / "COMPLETE").read_text().strip()
        for tag, root, purpose in (("v2", v2, "training"), ("r0", r0, "r0")):
            manifest = subset_manifest(root)
            for name in ("meta.json", "subset_images.csv"):
                if sha256_file(root / name) != manifest[name]:
                    raise ValueError("Assembled metadata differs from the sealed subset")
            meta = json.loads((root / "meta.json").read_bytes())
            if (
                meta["schema"],
                meta["purpose"],
                meta["assignment_sums_sha256"],
                meta["base_complete_sha256"],
            ) != (SCHEMA, purpose, inputs_sha256, base_complete):
                raise ValueError("Existing E02 subset has different input provenance")
            report[tag] = {
                "name": root.name,
                "complete": (root / "COMPLETE").read_text().strip(),
                "rows": len(_read_rows(root / "subset_images.csv")),
            }
            if tag == "v2":
                report.update(counts=meta["counts"], image_rejections=meta["image_rejections"])
    else:
        report = assemble(
            e01=e01,
            v2=v2,
            r0=r0,
            raw_dir=raw_dir,
            inputs=inputs,
            inputs_sha256=inputs_sha256,
            e01_approval=approval,
        )
    report.update(code_commit=code_commit, inputs_sha256=inputs_sha256)
    publish_bytes(pretty_json_bytes(report), status.directory, ASSEMBLY_REPORT, exclusive=True)
    return report


def run_job(
    *,
    work,
    vm_root,
    code_dir,
    code_commit,
    code_sha256,
    inputs,
    inputs_sha256,
    base_subset,
    base_approval,
    base_approval_sha256,
    raw_dir,
    campaign,
    arm,
    seed,
    phase,
):
    if phase not in ("prep_pilot", "parallel") or (
        phase == "prep_pilot" and (arm, seed) != ("pooled", 0)
    ):
        raise ValueError("Invalid E02 notebook job")
    if arm not in ("pooled", "fedavg") or seed not in (0, 1, 2):
        raise ValueError("Invalid E02 arm or seed")
    run_id = f"{campaign}-{arm}-seed{seed}"
    marker = shared_stop_marker(work, campaign, run_id)
    env = env_record()
    status = RoundStatus(work, run_id, campaign, code_commit, phase, env["gpu"])
    past_pilot = phase == "prep_pilot" and find_complete(status.directory, PILOT_REPORT)
    if past_pilot:
        return {"status": "pilot_already_recorded", "run_id": run_id}
    try:
        if phase == "parallel":
            require_g3(work, campaign, code_commit)

        relative_configs = [
            "configs/train/base.yaml",
            "configs/train/e02_v1.yaml",
            f"configs/train/e02_{arm}.yaml",
            str(inputs / "train_exclude.local.yaml"),
        ]
        overrides = [f"seed={seed}"]
        cfg = load_config([code_dir / p for p in relative_configs], overrides)
        validate_training_session(cfg, env, work, run_id, 1)
        if cfg.io.checkpoint_keep_every:
            raise ValueError("E02 retained checkpoints must never be pruned")
        if marker.is_file():
            status.sync()
            status.write("stopped_epoch20")
            return {"status": "stopped_epoch20", "run_id": run_id}

        if phase == "prep_pilot":
            if sha256_file(base_approval) != base_approval_sha256:
                raise ValueError("E01 assembly approval hash differs")
            report = _assembly_report(
                work,
                work / "subsets" / base_subset,
                raw_dir,
                inputs,
                inputs_sha256,
                base_approval,
                code_commit,
                status,
            )
        else:
            assembly = find_complete(status.directory, ASSEMBLY_REPORT)
            if assembly is None:
                raise ValueError("Committed assembly report is missing")
            report = json.loads(assembly.path.read_bytes())

        expected = _assembly_identity(report, code_commit, inputs_sha256)
        if set(expected) != {V2, R0}:
            raise ValueError("Assembly report lists unexpected subsets")
        status.write("waiting_for_approvals")
        approvals = wait_for_approvals(
            work, expected, timeout_s=APPROVAL_TIMEOUT_S if phase == "prep_pilot" else 0
        )
        for name, complete in expected.items():
            if (work / "subsets" / name / "COMPLETE").read_text().strip() != complete:
                raise ValueError(f"Drive COMPLETE differs from assembly report: {name}")

        status.write("preparing_weights")
        init = fetch_weights("yolo11n", vm_root / "weights")

        def train(stop_after_round=None):
            status.sync()
            status.write("training")
            result = run_entry(
                drive_work=work,
                vm_root=vm_root,
                code_dir=code_dir,
                code_commit=code_commit,
                code_sha256=code_sha256,
                subset_id=V2,
                run_id=run_id,
                configs=relative_configs,
                overrides=overrides,
                approval=approvals[V2],
                stop_after_round=stop_after_round,
                init_file=init,
                cache_images=True,
                e02_campaign=campaign,
                on_round_commit=lambda: status.sync(strict=False),
            )
            status.sync()
            return result

        if phase == "prep_pilot":
            result = train(1)
            if result["status"] != "stopped" or result["rounds_done"] != 1:
                raise ValueError("Pooled pilot did not commit exactly one round")
            pilot = {
                "run_id": run_id,
                "campaign": campaign,
                "code_commit": code_commit,
                "gpu": result["gpu"],
                "metrics": result["dry_run"],
                "v2_complete": expected[V2],
            }
            # This saved status means the one-round pilot is complete; parallel training awaits approval.
            status.write("waiting_for_g3")
            pub = publish_bytes(
                pretty_json_bytes(pilot), status.directory, PILOT_REPORT, exclusive=True
            )
            return {"status": "waiting_for_g3", "run_id": run_id, "report_sha256": pub.sha256}

        if (arm, seed) == ("pooled", 0):
            probe = train(4)
            if probe["status"] == "stopped_epoch20":
                status.write(
                    "stopped_epoch20",
                    validation=probe.get("epoch20_validation"),
                    parallel_stop_sha256=probe.get("parallel_stop_sha256"),
                )
                return {"status": "stopped_epoch20", "run_id": run_id}
            if not probe["epoch20_validation"]["passed"]:
                raise ValueError("Pooled seed 0 did not pass epoch-20 validation")
        result = train()
        status.write(result["status"])
        return {
            "status": result["status"],
            "run_id": run_id,
            "gpu": result["gpu"],
            "rounds_done": result.get("rounds_done"),
        }
    except Exception as exc:
        status.write(
            "error", error=redact_mount(str(exc), work).replace(str(work.parent), "<drive-project>")
        )
        raise

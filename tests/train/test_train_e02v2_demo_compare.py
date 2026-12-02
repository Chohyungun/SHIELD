import hashlib
import json

import pytest

from training.e02v2_demo_compare import main, summarize_run


def _write(folder, name, data):
    blob = json.dumps(data).encode()
    (folder / name).write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def _log(folder, name, rows):
    (folder / name).write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def test_cli_compares_both_states_and_an_empty_mirror(tmp_path):
    pooled, empty = tmp_path / "pooled", tmp_path / "empty"
    pooled.mkdir()
    empty.mkdir()
    operating = {
        "tp": 3,
        "fp": 1,
        "fn": 3,
        "size_640": {
            "all": {
                "small": {
                    "tp": 1,
                    "gt": 2,
                    "recall": 0.5,
                }
            }
        },
    }
    val = {
        "epochs_done": 10,
        "wall_seconds": 180,
        "precision_arg": "amp_bf16",
        "mosaic": 1,
        "mosaic_off_epochs": 3,
        "checkpoint": {"arch_yaml": "yolo11s.yaml", "input_wh": [960, 960]},
        "by_checkpoint": {
            "raw": {
                "val": {
                    "map50": 0.8,
                    "map50_95": 0.6,
                    "map50_per_class": [0.7, 0.9],
                    "operating": {"0.25": operating},
                }
            },
            "ema": {"val": {"map50": 0.6, "map50_95": 0.4, "map50_per_class": [0.5, 0.7]}},
        },
    }
    sha = _write(pooled, "val_report.json", val)
    _write(
        pooled,
        "diagnosis_val.json",
        {
            "split": "val",
            "val_report_sha256": sha,
            "models": {
                "raw": {
                    "photo": {
                        "0.25": {
                            "action_match_rate": 0.75,
                            "defect_photo_match_rate": 0.7,
                            "normal_photo_alarm_rate": 0,
                        }
                    }
                }
            },
        },
    )
    _log(
        pooled,
        "epochs.jsonl",
        [
            {
                "epoch": e,
                "mosaic_on": e < 8,
                "training": {"optimizer_steps": 10},
                "raw_val_map50": s,
            }
            for e, s in ((5, 0.45), (7, None), (8, None), (9, 0.65), (10, 0.8))
        ],
    )
    # This file is outside the validation allowlist and is never parsed.
    (pooled / "test_report.json").write_text("invalid JSON")
    out = tmp_path / "comparison"
    main(
        [
            "--run",
            f"pooled={pooled}",
            "--run",
            f"empty={empty}",
            "--note",
            "pooled=30",
            "--out",
            str(out),
        ]
    )
    run, missing = json.loads(out.with_suffix(".json").read_bytes())["runs"]
    assert (run["arch"], run["input_wh"], run["precision"]) == ("yolo11s", [960, 960], "amp_bf16")
    assert (
        run["mosaic_off_epochs"],
        run["epochs_done"],
        run["optimizer_steps"],
        run["wall_seconds"],
    ) == (3, 10, 50, 180)
    assert run["weights"]["raw"]["ap50_by_category"] == {"scratch": 0.7, "flaking": 0.9}
    assert run["weights"]["ema"]["map50_95"] == 0.4
    threshold = run["weights"]["raw"]["by_threshold"]["0.25"]
    assert (threshold["recall"], threshold["precision"], threshold["action_match_rate"]) == (
        0.5,
        0.75,
        0.75,
    )
    assert threshold["normal_photo_alarm_rate"] == 0 and threshold["size_640"]["small"]["tp"] == 1
    assert run["mosaic_curve"]["raw"] == {
        "before_mosaic_off": {"epoch": 5, "map50": 0.45},
        "after_mosaic_off": {"epoch": 9, "map50": 0.65},
        "last": {"epoch": 10, "map50": 0.8},
    }
    assert missing["epochs_done"] is None and missing["weights"]["ema"]["map50"] is None
    rendered = out.with_suffix(".md").read_text()
    assert all(value in rendered for value in ("960×960", "0.5 (1/2)", "0.65 (9)", "| empty |"))


def test_fedavg_counts_only_main_training_and_uses_client_epoch_for_boundary(tmp_path):
    def record(epoch, active):
        return {"epoch": epoch, "mosaic_on": active, "training": {"optimizer_steps": 6}}

    def row(number, local, raw, ema):
        return {
            "phase": "training",
            "round": number,
            "mosaic_on": local[0]["mosaic_on"],
            "clients": {s: local for s in ("s1", "s2", "s3")},
            "raw_val_map50": raw,
            "ema_val_map50": ema,
        }

    _log(
        tmp_path,
        "rounds.jsonl",
        [
            {**record(1, True), "phase": phase, "round": 1}
            for phase in ("comparison", "amp_comparison", "training_comparison")
        ]
        + [
            row(1, [record(1, True), record(2, True)], 0.4, 0.35),
            row(2, [record(3, True), record(4, False)], 0.5, 0.6),
        ],
    )
    run = summarize_run("fed", tmp_path, 1)
    assert (run["epochs_done"], run["optimizer_steps"], run["mosaic_off_epochs"]) == (4, 72, 1)
    assert run["first_mosaic_off_epoch"] == 4
    assert run["mosaic_curve"]["ema"]["before_mosaic_off"] == {"epoch": 2, "map50": 0.35}
    assert run["mosaic_curve"]["ema"]["after_mosaic_off"] == {"epoch": 4, "map50": 0.6}


def test_legacy_curve_uses_note_and_realized_goal(tmp_path):
    _log(
        tmp_path,
        "epochs.jsonl",
        [
            {"epoch": epoch, "epoch_goal": 30, "raw_val_map50": score}
            for epoch, score in [(20, 0.5), (25, 0.7), (30, 0.9)]
        ],
    )
    run = summarize_run("old", tmp_path, 10)
    assert run["first_mosaic_off_epoch"] == 21
    assert run["mosaic_curve"]["raw"]["before_mosaic_off"]["epoch"] == 20
    assert run["mosaic_curve"]["raw"]["after_mosaic_off"]["epoch"] == 25


@pytest.mark.parametrize("key", ["test", "scores_R0", "holdout", "field-test"])
@pytest.mark.parametrize("filename", ["val_report.json", "diagnosis_val.json", "rounds.jsonl"])
def test_refuses_nested_nonvalidation_key_even_in_ignored_rows(tmp_path, key, filename):
    _write(tmp_path, filename, {"record": [{key: {}}], "phase": "comparison"})
    with pytest.raises(ValueError, match="validation-only"):
        summarize_run("bad", tmp_path)


def test_refuses_wrong_diagnosis_report_pin(tmp_path):
    _write(tmp_path, "val_report.json", {})
    _write(tmp_path, "diagnosis_val.json", {"split": "val", "val_report_sha256": "0" * 64})
    with pytest.raises(ValueError, match="different validation report"):
        summarize_run("bad", tmp_path)

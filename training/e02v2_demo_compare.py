"""Compare interim runs from local validation mirrors without opening data or weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

THRESHOLDS = ("0.25", "0.5", "0.7")
BASES = ("raw", "ema")
CATEGORIES = ("scratch", "flaking")
SIZE_BINS = ("small", "medium", "large")
FORBIDDEN = re.compile(r"(?:^|[^a-z0-9])(?:test|r0|hold[-_ ]?out)(?:$|[^a-z0-9])", re.IGNORECASE)


def _validate_val(value, source):
    if isinstance(value, dict):
        for key, child in value.items():
            if FORBIDDEN.search(key) or (key == "split" and child != "val"):
                raise ValueError(
                    f"{source}: validation-only input has forbidden key or split {key!r}"
                )
            _validate_val(child, source)
    elif isinstance(value, list):
        for child in value:
            _validate_val(child, source)


def _object(text, source):
    value = json.loads(text)
    if not isinstance(value, dict):
        raise TypeError(f"{source}: expected a JSON object")
    _validate_val(value, source)
    return value


def _read(folder, name):
    path = folder / name
    if path.is_symlink():
        raise ValueError(f"{path}: expected a local regular file")
    if not path.exists():
        return None
    if not path.is_file():
        raise ValueError(f"{path}: expected a local regular file")
    return path.read_bytes()


def _ratio(tp, other):
    return tp / (tp + other) if tp is not None and other is not None and tp + other else None


def _metrics(val, diagnosis):
    categories = diagnosis.get("by_category") or {}
    ap = val.get("map50_per_class") or []
    by_threshold = {}
    for threshold in THRESHOLDS:
        operating = (val.get("operating") or {}).get(threshold, {})
        photo = (diagnosis.get("photo") or {}).get(threshold, {})
        boxes = {c: categories.get(c, {}).get("boxes", {}).get(threshold, {}) for c in CATEGORIES}
        counts = {k: operating.get(k) for k in ("tp", "fp", "fn")}
        for key, count in counts.items():
            if count is None and all(box.get(key) is not None for box in boxes.values()):
                counts[key] = sum(box[key] for box in boxes.values())
        sizes = (operating.get("size_640") or {}).get("all", {})
        by_threshold[threshold] = {
            "recall": _ratio(counts["tp"], counts["fn"]),
            "precision": _ratio(counts["tp"], counts["fp"]),
            "by_category": {
                c: {k: box.get(k) for k in ("recall", "precision")} for c, box in boxes.items()
            },
            "action_match_rate": photo.get("action_match_rate"),
            "defect_photo_match_rate": photo.get("defect_photo_match_rate"),
            "normal_photo_alarm_rate": photo.get("normal_photo_alarm_rate"),
            "size_640": {
                size: {k: sizes.get(size, {}).get(k) for k in ("recall", "tp", "gt")}
                for size in SIZE_BINS
            },
        }
    return {
        "map50": val.get("map50", diagnosis.get("map50")),
        "map50_95": val.get("map50_95", diagnosis.get("map50_95")),
        "ap50_by_category": {
            c: ap[i] if i < len(ap) else categories.get(c, {}).get("ap50")
            for i, c in enumerate(CATEGORIES)
        },
        "by_threshold": by_threshold,
    }


def _curve(points, flags, off, goal, mosaic):
    first_off = None
    if mosaic != 0 and off != 0:
        seen_on = False
        for epoch, on in sorted(flags.items()):
            if seen_on and on is False:
                first_off = epoch
                break
            seen_on |= on is True
        if not flags and off is not None and goal is not None and 0 < off < goal:
            boundary = goal - off + 1
            if points and boundary <= points[-1]["epoch"]:
                first_off = boundary
    result = {}
    for basis in BASES:
        measured = [
            {"epoch": p["epoch"], "map50": p[basis]} for p in points if p[basis] is not None
        ]
        before, after = [], []
        if first_off is not None:
            before = [p for p in measured if p["epoch"] < first_off]
            after = [p for p in measured if p["epoch"] >= first_off]
        result[basis] = {
            "before_mosaic_off": before[-1] if before else None,
            "after_mosaic_off": after[0] if after else None,
            "last": measured[-1] if measured else None,
        }
    return first_off, result


def summarize_run(name, folder, note=None):
    if not folder.is_dir():
        raise ValueError(f"{name}: not a run directory: {folder}")
    val_blob = _read(folder, "val_report.json")
    diag_blob = _read(folder, "diagnosis_val.json")
    val = _object(val_blob, folder / "val_report.json") if val_blob is not None else {}
    diag = _object(diag_blob, folder / "diagnosis_val.json") if diag_blob is not None else {}
    pin = diag.get("val_report_sha256")
    if pin is not None and val_blob is not None and pin != hashlib.sha256(val_blob).hexdigest():
        raise ValueError(f"{name}: diagnosis pins a different validation report")
    logs = {
        filename: blob
        for filename in ("epochs.jsonl", "rounds.jsonl")
        if (blob := _read(folder, filename)) is not None
    }
    if len(logs) > 1:
        raise ValueError(f"{name}: expected one training log per run directory")
    filename, blob = next(iter(logs.items()), (None, b""))
    fedavg = filename == "rounds.jsonl" or "rounds_done" in val
    rows = [
        _object(line, f"{folder / filename}:{lineno}")
        for lineno, line in enumerate(blob.splitlines(), 1)
        if line.strip()
    ]
    rows = [row for row in rows if row.get("phase", None if fedavg else "training") == "training"]
    unit = "round" if fedavg else "epoch"
    rows = sorted((row for row in rows if unit in row), key=lambda row: row[unit])
    if len({row[unit] for row in rows}) != len(rows):
        raise ValueError(f"{name}: duplicate training {unit} in the log")
    last = rows[-1] if rows else {}
    records = (
        [e for row in rows for history in (row.get("clients") or {}).values() for e in history]
        if fedavg
        else rows
    )
    steps = [(row.get("training") or {}).get("optimizer_steps") for row in records]
    complete_counts = not fedavg or all(row.get("clients") for row in rows)
    optimizer_steps = (
        sum(steps)
        if complete_counts and steps and all(step is not None for step in steps)
        else None
    )
    off = val.get("mosaic_off_epochs")
    if off is None:
        off = note
    mosaic = val.get("mosaic")
    precision = val.get("precision_arg") or val.get("precision") or last.get("precision")
    local_epochs = val.get("local_epochs")
    if fedavg and local_epochs is None and last.get("clients"):
        local_epochs = max(map(len, last["clients"].values()))
    width = local_epochs if fedavg else 1
    done = val.get(f"{unit}s_done", last.get(unit))
    epochs = done * width if done is not None and width else None
    goal = last.get(f"{unit}_goal", done if val else None)
    flags = {
        row["epoch"]: row["mosaic_on"] for row in records if "epoch" in row and "mosaic_on" in row
    }
    points = [
        {"epoch": row[unit] * width, **{b: row.get(f"{b}_val_map50") for b in BASES}}
        for row in rows
        if width
    ]
    first_off, curve = _curve(points, flags, off, goal * width if goal and width else None, mosaic)
    elapsed = last.get("elapsed_seconds")
    if elapsed is not None:
        elapsed += last.get("final_validation_seconds", 0)
    checkpoint = val.get("checkpoint") or {}
    arch_yaml = checkpoint.get("arch_yaml")
    return {
        "run": name,
        "arch": val.get("arch")
        or diag.get("arch")
        or (Path(arch_yaml).stem if arch_yaml else None),
        "input_wh": val.get("input_wh") or diag.get("input_wh") or checkpoint.get("input_wh"),
        "precision": precision,
        "mosaic": mosaic,
        "mosaic_off_epochs": off,
        "epochs_done": epochs,
        "optimizer_steps": optimizer_steps,
        "wall_seconds": val.get("wall_seconds", elapsed),
        "first_mosaic_off_epoch": first_off,
        "mosaic_curve": curve,
        "weights": {
            b: _metrics(
                (val.get("by_checkpoint") or {}).get(b, {}).get("val") or {},
                (diag.get("models") or {}).get(b) or {},
            )
            for b in BASES
        },
    }


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _table(header, rows):
    def line(row):
        return "| " + " | ".join(map(_cell, row)) + " |"

    return [line(header), line(["---"] * len(header)), *(line(row) for row in rows)]


def markdown(runs):
    lines = ["# 임시 모델 검증 비교", "", "## 실행", ""]
    lines += _table(
        (
            "실행",
            "모델",
            "입력",
            "정밀도",
            "모자이크 확률",
            "끝 N epoch",
            "처리 epoch",
            "step",
            "벽시계(s)",
        ),
        (
            (
                r["run"],
                r["arch"],
                "×".join(map(str, r["input_wh"] or [])),
                r["precision"],
                r["mosaic"],
                r["mosaic_off_epochs"],
                r["epochs_done"],
                r["optimizer_steps"],
                r["wall_seconds"],
            )
            for r in runs
        ),
    )
    lines += ["", "## 객체탐지 AP", ""]
    lines += _table(
        ("실행", "가중치", "mAP50", "mAP50–95", "스크래치 AP50", "도막떨어짐 AP50"),
        (
            (
                r["run"],
                b,
                m["map50"],
                m["map50_95"],
                *(m["ap50_by_category"][c] for c in CATEGORIES),
            )
            for r in runs
            for b, m in r["weights"].items()
        ),
    )
    lines += ["", "## 임계값별 검증", "", "크기별 재현율의 괄호 안은 검출 수/정답 수입니다.", ""]

    def size_cell(row):
        value = _cell(row["recall"])
        return f"{value} ({row['tp']}/{row['gt']})".strip() if row["gt"] is not None else value

    lines += _table(
        (
            "실행",
            "가중치",
            "점수",
            "상자 재현율",
            "상자 정밀도",
            "스크래치 R/P",
            "도막떨어짐 R/P",
            "사진 진단 일치",
            "결함 사진 일치",
            "정상 사진 오탐",
            "소형(640)",
            "중형(640)",
            "대형(640)",
        ),
        (
            (
                r["run"],
                b,
                t,
                v["recall"],
                v["precision"],
                *(
                    " / ".join(
                        _cell(v["by_category"][c][k]) for k in ("recall", "precision")
                    ).strip(" /")
                    for c in CATEGORIES
                ),
                v["action_match_rate"],
                v["defect_photo_match_rate"],
                v["normal_photo_alarm_rate"],
                *(size_cell(v["size_640"][size]) for size in SIZE_BINS),
            )
            for r in runs
            for b, m in r["weights"].items()
            for t, v in m["by_threshold"].items()
        ),
    )
    lines += [
        "",
        "## 모자이크 전후 val mAP50",
        "",
        "값 뒤 괄호는 처리가 끝난 epoch 번호입니다.",
        "",
    ]
    lines += _table(
        (
            "실행",
            "가중치",
            "첫 비활성 epoch",
            "끄기 전 마지막 측정",
            "끄기 후 첫 측정",
            "마지막 측정",
        ),
        (
            (
                r["run"],
                b,
                r["first_mosaic_off_epoch"],
                *(
                    f"{_cell(p['map50'])} ({p['epoch']})" if p is not None else None
                    for p in curve.values()
                ),
            )
            for r in runs
            for b, curve in r["mosaic_curve"].items()
        ),
    )
    return "\n".join([*lines, ""])


def _assignments(values, option):
    result = {}
    for value in values:
        name, equals, setting = value.partition("=")
        if not equals or not name or not setting or name in result:
            raise ValueError(f"{option}: expected a unique NAME=VALUE, got {value!r}")
        result[name] = setting
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--note", action="append", default=[], metavar="NAME=OFF_EPOCHS")
    parser.add_argument(
        "--out", type=Path, default=Path("demo_compare"), help="output filename prefix"
    )
    args = parser.parse_args(argv)
    try:
        inputs = _assignments(args.run, "--run")
        notes = _assignments(args.note, "--note")
        if not notes.keys() <= inputs.keys() or any(
            not value.isdecimal() for value in notes.values()
        ):
            raise ValueError("--note expects a run name and a nonnegative integer epoch count")
        runs = [
            summarize_run(n, Path(d), int(notes[n]) if n in notes else None)
            for n, d in inputs.items()
        ]
        md, data = Path(f"{args.out}.md"), Path(f"{args.out}.json")
        if any(
            data.resolve() == (Path(d) / name).resolve()
            for d in inputs.values()
            for name in ("val_report.json", "diagnosis_val.json")
        ):
            raise ValueError("Output must be separate from the validation input files")
        payload = json.dumps(
            {"split": "val", "runs": runs}, ensure_ascii=False, indent=2, allow_nan=False
        )
        md.write_text(markdown(runs), encoding="utf-8")
        data.write_text(payload + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

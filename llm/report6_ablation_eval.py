"""Evaluate exactly the frozen 75 Report 6 v1 validation rows and compare adapter methods."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from time import monotonic

from llm.approval import GateError, file_sha256, write_new_json
from llm.colab_smoke import _offline
from llm.report6 import (
    FRAME_COUNT_PROFILE,
    MODEL_ID,
    MODEL_REVISION,
    RUNTIME_REVISION,
    digest,
    render_qwen,
)
from llm.report6_ablation_gguf import check_targets, export_adapter
from llm.report6_ablation_training import DATASET_SHA, METHOD_RUNS
from llm.report6_data import rows_jsonl, write_jsonl
from llm.report6_rehearsal_eval import (
    ANSWER_KEYS,
    CITATION,
    FORBIDDEN,
    REF_KEYS,
    SCHEMA,
    SCORER_SHA,
    STOP_IDS,
    distribution,
)
from llm.report6_sft import INPUT_TOKENS, OUTPUT_TOKENS, check_file
from llm.statement_validation_r2 import StrictFailure, parse

PATHS = ("merged_bf16", "merged_q4", "separate_q4")
PHONE_PATH = "merged_q4"
CONTEXT_SHA = "bb42e3d36e6abbcf176f89105edece4c713b53ae3df509b0b3280ecae801300a"
NATIVE_METRICS = re.compile(rb"^NOVA_METRICS (\d+) (\d+) (\d+) (-?\d+)$", re.MULTILINE)


def validation_rows(dataset: Path, context_path: Path) -> tuple[list[dict], list[dict]]:
    check_file(dataset, DATASET_SHA)
    check_file(context_path, CONTEXT_SHA)
    meta = json.loads(dataset.read_bytes())
    if set(meta["files"]) != {"train.jsonl", "validation.jsonl"}:
        raise GateError("Only the fixed formal Colab inputs are permitted")
    validation = dataset.parent / "validation.jsonl"
    check_file(validation, meta["files"][validation.name])
    rows, contexts = rows_jsonl(validation), rows_jsonl(context_path)
    if (len(rows) != 75 or len(contexts) != 75
            or [row["qa_id"] for row in rows] != [context["case_id"] for context in contexts]
            or len({row["qa_id"] for row in rows}) != 75):
        raise GateError("75 unique formal validation rows in the frozen order required")
    for row, ctx in zip(rows, contexts, strict=True):
        prompt = json.loads(row["messages"][1]["content"])
        observation = prompt["observation"]
        bundle = ctx["bundle"]
        if (bundle["detection_frames"] != prompt["detection_frames"]
                or ctx["observation_texts"][0] != prompt["text_summary"]
                or ctx["observation_texts"][1] + f" 검출 프레임 {bundle['detection_frames']}장."
                   != prompt["observation_rationale"]):
            raise GateError("Scorer context observation differs from frozen validation")
        for key in ("302", "303"):
            value = observation.get(key, {"maximum": 0, "cumulative": 0, "score": None})
            score = None if value["score"] is None else float(value["score"])
            if (bundle["max_boxes_per_frame_by_class"][key], bundle["cumulative_detections_by_class"][key],
                    bundle["max_score_by_class"][key]) != (value["maximum"], value["cumulative"], score):
                raise GateError("Scorer context counts differ from frozen validation")
        expected = [(item["entry_id"], item["text"], item["kind"]) for item in prompt["retrieved"]]
        if expected != [(item["entry_id"], item["text"], item["kind"]) for item in ctx["retrieval"]]:
            raise GateError("Scorer context lookup differs from frozen validation")
    return rows, contexts


def run_artifact(root: Path, method: str) -> tuple[dict, dict]:
    if not (root / "SHA256SUMS").is_file():
        raise GateError(f"Complete run publication required: {root.name}")
    pins = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or str(rel) != name or name in pins:
            raise GateError("Invalid or duplicate artifact path")
        pins[name] = sha
    for name in ("TRAINING.json", "PROMPT.json", "QUANTIZATION.json"):
        check_file(root / name, pins[name])
    train = json.loads((root / "TRAINING.json").read_bytes())
    prompt = json.loads((root / "PROMPT.json").read_bytes())
    quant = json.loads((root / "QUANTIZATION.json").read_bytes())
    if (train["sft_run_id"] != METHOD_RUNS[method] or train["model_id"] != MODEL_ID
            or train["revision"] != MODEL_REVISION or train["dataset_sha256"] != DATASET_SHA
            or train["epochs"] != 3 or train["optimizer_steps"] != 99 or train["processed_examples"] != 1575
            or train["dtype"] != "torch.bfloat16" or "L4" not in train["cuda"]
            or train["rehearsal"] is not False or train.get("training_method", "lora") != method
            or prompt.get("prompt_profile") != FRAME_COUNT_PROFILE or train["prompt_template_sha"] != digest(prompt)
            or quant["sft_run_id"] != train["sft_run_id"] or quant["training_sha256"] != pins["TRAINING.json"]
            or quant["runtime_revision"] != RUNTIME_REVISION):
        raise GateError("Wrong model, formal v1 dataset, training run, or runtime provenance")
    return pins, train


def run_file(root: Path, pins: dict, name: str) -> Path:
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise GateError("Run artifact escapes its root")
    check_file(path, pins[name])
    return path


def training_metrics(train: dict, root: Path, pins: dict) -> dict:
    trainable = train.get("trainable_parameters")
    total = train.get("total_parameters")
    if trainable is None or total is None:
        trainable = safetensors_parameter_count(run_file(root, pins, "adapter/adapter_model.safetensors"))
        total = trainable
        for name in pins:
            if name.startswith("merged/") and name.endswith(".safetensors"):
                total += safetensors_parameter_count(run_file(root, pins, name))
    if not 0 < trainable < total:
        raise GateError("Missing or invalid training parameter count")
    timings = train["optimizer_step_timings"]
    if len(timings) != 99:
        raise GateError("Complete optimizer timings required")
    return {
        "trainable_parameters": trainable, "total_parameters": total,
        "trainable_percent": 100 * trainable / total,
        "peak_allocated_bytes": train["peak_allocated_bytes"],
        "peak_reserved_bytes": train["peak_reserved_bytes"],
        "wall_seconds": train["wall_seconds"],
        "gpu": train["cuda"], "step_seconds": distribution([row["seconds"] for row in timings]),
        "compression_seconds": distribution([row["compression_seconds"] for row in timings
                                              if "compression_seconds" in row]),
    }


def safetensors_parameter_count(path: Path) -> int:
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 16 * 1024**2:
            raise GateError("Invalid safetensors header size")
        header = json.loads(stream.read(size))
    return sum(math.prod(value["shape"]) for key, value in header.items() if key != "__metadata__")


class FirstToken:
    def __init__(self):
        self.events = []

    def put(self, value):
        if len(self.events) < 2:
            self.events.append(monotonic())

    def end(self):
        pass


def capture_gpu(rows: list[dict], artifact: Path, pins: dict, output: Path, *, work_root: Path | None = None) -> str:
    _offline()
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    if (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
            or "L4" not in torch.cuda.get_device_name(0)):
        raise GateError("Merged BF16 validation requires L4")
    names = {name: sha for name, sha in pins.items() if name.startswith("merged/")}
    if "merged/config.json" not in names or not any(name.endswith(".safetensors") for name in names):
        raise GateError("Published merged BF16 checkpoint missing")
    scratch = work_root or (Path("/content") if os.environ.get("COLAB_RELEASE_TAG") else None)
    with tempfile.TemporaryDirectory(prefix="nova508-ablation-bf16-", dir=scratch) as local:
        directory = Path(local)
        for name, sha in names.items():
            target = directory / PurePosixPath(name).relative_to("merged")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(artifact / name, target)
            check_file(target, sha)
        access = {"local_files_only": True, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(directory, fix_mistral_regex=False, **access)
        if (tokenizer.pad_token_id, tokenizer.eos_token_id) != STOP_IDS:
            raise GateError("Formal tokenizer stop IDs changed")
        model = Qwen3_5ForCausalLM.from_pretrained(directory, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa", **access).to("cuda").eval()
        with output.open("x", encoding="utf-8") as stream, torch.inference_mode():
            for index, row in enumerate(rows, 1):
                encoded = tokenizer(render_qwen(row["messages"]), return_tensors="pt",
                                    add_special_tokens=False).to("cuda")
                count = encoded.input_ids.shape[-1]
                if count > INPUT_TOKENS:
                    raise GateError("Validation prompt exceeds production token budget")
                torch.cuda.synchronize()
                started = monotonic()
                probe = FirstToken()
                result = model.generate(**encoded, do_sample=False, max_new_tokens=OUTPUT_TOKENS,
                                        eos_token_id=list(STOP_IDS), pad_token_id=STOP_IDS[0], streamer=probe)
                torch.cuda.synchronize()
                end = monotonic()
                tokens = result[0, count:].tolist()
                stopped = tokens[-1] if tokens and tokens[-1] in STOP_IDS else None
                if stopped is not None:
                    tokens.pop()
                raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                measured = {"case_id": row["qa_id"], "raw": raw, "prompt_tokens": count, "tokens": len(tokens),
                            "returncode": 0 if stopped is not None and tokens else 4,
                            "stop_token": stopped, "latency_ms": math.ceil((end - started) * 1000),
                            "ttft_ms": (probe.events[1] - started) * 1000
                            if len(probe.events) > 1 and tokens else None}
                stream.write(json.dumps(measured, ensure_ascii=False) + "\n")
                print(f"L1G_BF16 {index}/75 tokens={len(tokens)} ms={measured['latency_ms']}", flush=True)
    return digest(names)


def capture_native(rows: list[dict], binary: Path, model: Path, output: Path, adapter: Path | None) -> str:
    if subprocess.check_output([str(binary), "runtime"], text=True, timeout=20).strip() != RUNTIME_REVISION:
        raise GateError("Native evaluation runtime revision mismatch")
    mode = "generate-eval-adapter" if adapter else "generate-eval"
    argv = [str(binary), mode, str(model), "-"]
    if adapter:
        argv.append(str(adapter))
    with output.open("x", encoding="utf-8") as stream:
        for index, row in enumerate(rows, 1):
            started = monotonic()
            result = subprocess.run(argv, input=render_qwen(row["messages"]).encode(), capture_output=True,
                                    timeout=120, check=False)
            metric = NATIVE_METRICS.search(result.stderr)
            if result.returncode not in (0, 4) or not metric:
                with output.with_suffix(".error.log").open("xb") as diagnostic:
                    diagnostic.write(result.stderr)
                raise GateError(f"Native {mode} failed at {index}/75 (exit {result.returncode})")
            prompt_tokens, tokens, first_us, stopped = map(int, metric.groups())
            measured = {"case_id": row["qa_id"], "raw": result.stdout.decode("utf-8", errors="replace"),
                        "prompt_tokens": prompt_tokens, "tokens": tokens, "stop_token": stopped,
                        "returncode": result.returncode, "latency_ms": math.ceil((monotonic() - started) * 1000),
                        "ttft_ms": first_us / 1000 if tokens else None}
            stream.write(json.dumps(measured, ensure_ascii=False) + "\n")
            print(f"L1G_MAC {mode} {index}/75 tokens={tokens} ms={measured['latency_ms']}", flush=True)
    model_sha = file_sha256(model)
    return model_sha if not adapter else digest({"base_sha256": model_sha, "adapter_sha256": file_sha256(adapter)})


def score(rows, contexts, output: Path, scorer: Path, capture: Path, path: str,
          asset_sha: str, train: dict, measures: dict, run_sum: str, scorer_python: str,
          separate_base_sha: str | None = None) -> None:
    check_file(scorer, SCORER_SHA)
    samples = rows_jsonl(capture)
    if [row["qa_id"] for row in rows] != [record["case_id"] for record in samples]:
        raise GateError("Generated samples must cover all 75 validation IDs exactly once")
    gen = {"model_id": MODEL_ID, "gguf_sha256": asset_sha, "sft_run_id": train["sft_run_id"],
           "prompt_template_sha": train["prompt_template_sha"]}
    controls, scored = [], []
    timestamp = datetime.now(UTC).isoformat()
    exact = json_count = 0
    for row, context, sample in zip(rows, contexts, samples, strict=True):
        try:
            parse(sample["raw"].encode())
            answer = json.loads(sample["raw"])
            json_count += 1
        except (StrictFailure, ValueError):
            answer = None
        envelope = {"bundle_id": context["bundle"]["bundle_id"], "generator": gen,
                    "retrieved": [{key: item[key] for key in REF_KEYS} for item in context["retrieval"]],
                    "latency_ms": sample["latency_ms"], "generated_at": timestamp,
                    "status": "ok" if context["retrieval"] else "no_kb_hit"}
        complete = sample["returncode"] == 0
        if complete and isinstance(answer, dict) and answer.keys() == ANSWER_KEYS:
            result = {**envelope, **answer}
        else:
            result = sample["raw"] if complete and answer is None else None
        exact += int(complete and answer == row["answer"])
        metrics = {"tokens": sample["tokens"]}
        if sample["ttft_ms"] is not None:
            metrics["ttft_ms"] = sample["ttft_ms"]
        scored.append({**context, "output": result, "metrics": metrics})
        controls.append({**context, "output": {**envelope, **row["answer"]}})

    def run(label, cases):
        source = output / (label + ".q1-input.jsonl")
        write_jsonl(source, cases)
        result = json.loads(subprocess.check_output([scorer_python, "-B", str(scorer), "--schema", str(SCHEMA),
                                                     str(source)], timeout=120))
        write_new_json(output / (label + ".q1-score.json"), result)
        return result["rows"]

    results = run("generated", scored)
    gold = run("gold_control", controls)
    if len(results) != 75 or len(gold) != 75 or not all(row["passed"] for row in gold):
        raise GateError("B Q1 gold controls must pass all 75 frozen validation rows")
    issues = Counter(key for row in results for key in row["issues"])
    report = {"schema": "nova508.report6.lora-ablation-validation.v1", "run_id": train["sft_run_id"],
              "path": path, "rows": 75, "scorer_sha256": SCORER_SHA, "dataset_sha256": DATASET_SHA,
              "asset_sha256": asset_sha, "scorer_asset_field": {"merged_bf16": "merged_inventory_digest",
                "merged_q4": "gguf_file_sha256", "separate_q4": "base_adapter_inventory_digest"}[path],
              "separate_base_sha256": separate_base_sha,
              "artifact_sums_sha256": run_sum, "prompt_template_sha": train["prompt_template_sha"],
              "strict_pass": sum(row["passed"] for row in results), "exact_gold": exact,
              "raw_json_valid": json_count, "schema_valid": sum(row["schema_ok"] for row in results),
              "gold_control_pass": 75, "issues": dict(issues),
              "forbidden_rows": sum(bool(FORBIDDEN.intersection(row["issues"])) for row in results),
              "citation_failure_rows": sum(bool(CITATION.intersection(row["issues"])) for row in results),
              "output_tokens": distribution([row["tokens"] for row in samples]),
              "output_chars": distribution([len(row["raw"]) for row in samples]),
              "latency_ms": distribution([row["latency_ms"] for row in samples]),
              "ttft_ms": distribution([row["ttft_ms"] for row in samples if row["ttft_ms"] is not None]),
              "training": measures}
    write_new_json(output / "VALIDATION.json", report)
    print("L1G_EVAL " + json.dumps(report, ensure_ascii=False, sort_keys=True), flush=True)


def evaluate(args) -> None:
    check_file(args.scorer, SCORER_SHA)
    rows, contexts = validation_rows(args.dataset, args.context)
    pins, train = run_artifact(args.artifact, args.method)
    measures = training_metrics(train, args.artifact, pins)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    capture = args.output / "generation.jsonl"
    separate_base_sha = None
    if args.path == "merged_bf16":
        asset = capture_gpu(rows, args.artifact, pins, capture, work_root=args.work_root)
    elif args.path == "merged_q4":
        model = run_file(args.artifact, pins, "gguf/model-Q4_K_M.gguf")
        asset = capture_native(rows, args.native, model, capture, None)
    else:
        base_root = args.separate_base or args.artifact
        base_method = args.separate_base_method or args.method
        base_pins, _ = run_artifact(base_root, base_method)
        base_relative = "separate/model-Q4_K_M.gguf"
        base = run_file(base_root, base_pins, base_relative)
        separate_base_sha = base_pins[base_relative]
        if args.method == "lora":
            adapter = args.output / "adapter-f16.gguf"
            for name in ("adapter/adapter_config.json", "adapter/adapter_model.safetensors", "merged/config.json"):
                run_file(args.artifact, pins, name)
            export_adapter(args.converter_python, args.runtime, args.artifact / "adapter", args.artifact / "merged",
                           adapter, monotonic() + 180)
            check_targets(args.converter_python, args.runtime, base, adapter,
                          args.output / "targets.log", monotonic() + 90)
        else:
            adapter = run_file(args.artifact, pins, "separate/adapter-f16.gguf")
            if separate_base_sha != pins[base_relative]:
                raise GateError("Separate Q4 route requires the same base in every method")
        asset = capture_native(rows, args.native, base, capture, adapter)
    score(rows, contexts, args.output, args.scorer, capture, args.path, asset, train, measures,
          file_sha256(args.artifact / "SHA256SUMS"), args.scorer_python, separate_base_sha)


def choose(reports: dict) -> dict:
    if set(reports) != {(method, path) for method in METHOD_RUNS for path in PATHS}:
        return {"decision": "pending", "phone_path": PHONE_PATH, "missing": [
            f"{method}/{path}" for method in METHOD_RUNS for path in PATHS if (method, path) not in reports]}
    baseline = reports["lora", PHONE_PATH]
    eligible = []
    for method in ("qlora", "carlora"):
        report = reports[method, PHONE_PATH]
        if (report["strict_pass"] >= baseline["strict_pass"] + 3
                and report["forbidden_rows"] <= baseline["forbidden_rows"]
                and report["citation_failure_rows"] <= baseline["citation_failure_rows"]):
            eligible.append(method)
    eligible.sort(key=lambda method: (-reports[method, PHONE_PATH]["strict_pass"],
                                      reports[method, PHONE_PATH]["forbidden_rows"],
                                      reports[method, PHONE_PATH]["citation_failure_rows"],
                                      reports[method, PHONE_PATH]["training"]["step_seconds"]["p50"], method))
    return {"decision": eligible[0] if eligible else "lora", "phone_path": PHONE_PATH,
            "min_additional_passes": 3, "eligible": eligible}


def summarize(args) -> None:
    reports = {}
    for folder in args.receipt_root:
        for path in sorted(folder.glob("*/VALIDATION.json")):
            item = json.loads(path.read_bytes())
            method = next((key for key, run in METHOD_RUNS.items() if item["run_id"] == run), None)
            tag = (method, item["path"])
            if (method is None or item["path"] not in PATHS or item["dataset_sha256"] != DATASET_SHA
                    or item["scorer_sha256"] != SCORER_SHA or item["rows"] != 75
                    or item["gold_control_pass"] != 75 or tag in reports):
                raise GateError(f"Invalid or duplicate validation record: {path}")
            reports[tag] = item
    for method in METHOD_RUNS:
        receipts = [reports[method, path] for path in PATHS if (method, path) in reports]
        if len({(row["artifact_sums_sha256"], row["prompt_template_sha"]) for row in receipts}) > 1:
            raise GateError(f"Different checkpoints or prompts for {method}")
    if len({row["prompt_template_sha"] for row in reports.values()}) > 1:
        raise GateError("Evaluation prompts differ across methods")
    if len({row["separate_base_sha256"] for (_, path), row in reports.items() if path == "separate_q4"}) > 1:
        raise GateError("Separate adapter evaluation used different Q4 bases")
    decision = choose(reports)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_new_json(args.output / "COMPARISON.json", {"decision": decision, "reports": list(reports.values())})
    lines = ["# LoRA 학습 방식 비교", "",
             "| 방식 | 생성 경로 | B Q1 통과 | 정답 일치 | 금지 주장 | 근거 실패 | 토큰 P50 | 지연 P50(ms) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    training = ["", "| 방식 | 학습 / 전체 파라미터 | 비율(%) | GPU allocated / reserved (GiB) | 단계 P50(s) | 벽시계(s) |",
                "|---|---:|---:|---:|---:|---:|"]
    for method in METHOD_RUNS:
        for path in PATHS:
            if (row := reports.get((method, path))) is None:
                continue
            lines.append(f"| {method} | {path} | {row['strict_pass']}/75 | {row['exact_gold']}/75 | "
                         f"{row['forbidden_rows']} | {row['citation_failure_rows']} | "
                         f"{row['output_tokens']['p50']} | {row['latency_ms']['p50']} |")
        measures = next((row["training"] for tag, row in reports.items() if tag[0] == method), None)
        if measures:
            training.append(f"| {method} | {measures['trainable_parameters']} / {measures['total_parameters']} | "
                            f"{measures['trainable_percent']:.4f} | {measures['peak_allocated_bytes']/2**30:.2f} / "
                            f"{measures['peak_reserved_bytes']/2**30:.2f} | {measures['step_seconds']['p50']} | "
                            f"{measures['wall_seconds']:.2f} |")
    lines.extend(training)
    baseline, car = (reports.get((name, PHONE_PATH)) for name in ("lora", "carlora"))
    if baseline and car:
        a, b = baseline["training"], car["training"]
        ratio = b["step_seconds"]["p50"] / a["step_seconds"]["p50"]
        lines.extend(["", f"CAR-LoRA 방식 적용(직접 구현)의 단계 중앙값은 LoRA 대비 {ratio:.3f}배였다."])
        if ratio > 1.5:
            lines.append(f"1.5배 목표를 초과했다. 가중치 왕복 구간의 단계별 중앙값은 "
                         f"{b['compression_seconds']['p50']}초이며 상세 시간은 TRAINING.json에 있다.")
    lines.extend(["", f"앱 모델 선택은 {decision['decision']}이다. 비교 경로는 `{PHONE_PATH}`이다.", ""])
    if decision["decision"] == "pending":
        lines.append("미수신 결과는 " + ", ".join(decision["missing"]) + "이다.")
    with (args.output / "COMPARISON.md").open("x", encoding="utf-8") as report:
        report.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    check = commands.add_parser("evaluate")
    for name in ("dataset", "context", "scorer", "artifact", "output"):
        check.add_argument(f"--{name}", type=Path, required=True)
    for name in ("native", "runtime", "separate-base"):
        check.add_argument(f"--{name}", type=Path)
    check.add_argument("--work-root", type=Path, help="existing local directory for the BF16 checkpoint copy")
    check.add_argument("--scorer-python", default=sys.executable)
    check.add_argument("--converter-python", default=sys.executable)
    check.add_argument("--path", choices=PATHS, required=True)
    check.add_argument("--method", choices=METHOD_RUNS, required=True)
    check.add_argument("--separate-base-method", choices=("qlora", "carlora"))
    check.set_defaults(run=evaluate)
    compare = commands.add_parser("compare")
    compare.add_argument("--receipt-root", type=Path, action="append", required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.set_defaults(run=summarize)
    args = parser.parse_args()
    if getattr(args, "work_root", None) is not None and not args.work_root.is_dir():
        parser.error("--work-root must be an existing directory")
    args.run(args)


if __name__ == "__main__":
    main()

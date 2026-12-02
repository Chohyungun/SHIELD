"""Generate and score the frozen run-e rehearsal validation cases."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from time import monotonic
from uuid import NAMESPACE_URL, uuid5

from llm.approval import GateError, file_sha256, write_new_json
from llm.colab_smoke import _offline
from llm.report6 import MODEL_ID, MODEL_REVISION, RUNTIME_REVISION, digest, render_qwen, summarize
from llm.report6_data import (
    ORIGIN,
    REHEARSAL_QUOTAS,
    _scene,
    candidate_entries,
    rows_jsonl,
    write_jsonl,
)
from llm.report6_sft import INPUT_TOKENS, OUTPUT_TOKENS, check_file
from llm.statement_validation_r2 import StrictFailure, parse

RUN = "rehearsal-20261130e"
DATASET_SHA = "77aae80b8406007be250009827e9a3c7a695cba3ff3a6788ba89576c4f1c6bcd"
RUN_SUMS_SHA = "141f4db0639be195f872c5ea736f71567e90614c001c9a3ccebaddb4ead9ec7b"
MODEL_SHA = "db47259f8eb199341f0583cf09d2123452a5390b591095d0a85487992d4e9ca5"
SCORER_SHA = "675d0eab88d85f517c293e8784a4c83b8996787115d20cd2a08ca6eba1e0d4cb"
SCHEMA = Path(__file__).with_name("contracts") / "report6_v1/explanation.v1.schema.json"
ANSWER_KEYS = {"text_summary", "text_rationale", "causes", "actions"}
REF_KEYS = ("entry_id", "doc_id", "page", "section")
STOP_IDS = (248044, 248046)
FORBIDDEN = {"pass_claim", "safety_claim", "certain_cause", "thickness_claim", "physical_count"}
CITATION = {"citation_format", "transport_citation_format", "citation_not_retrieved", "citation_kind_mismatch",
            "citation_text_mismatch", "uncited_statement", "missing_deferral", "retrieval_mismatch"}


def read_validation(dataset: Path) -> tuple[dict, list[dict]]:
    check_file(dataset, DATASET_SHA)
    metadata = json.loads(dataset.read_bytes())
    path = dataset.with_name("validation.jsonl")
    check_file(path, metadata["files"][path.name])
    rows = rows_jsonl(path)
    if len(rows) != 50 or any(row["rehearsal"] is not True for row in rows):
        raise GateError("Expected 50 frozen rehearsal validation rows")
    return metadata, rows


def build_context(dataset: Path, source_table: Path, output: Path) -> None:
    meta, rows = read_validation(dataset)
    check_file(source_table, meta["knowledge_source_table_sha256"])
    entries = {entry.entry_id: entry for entry in candidate_entries(source_table)}
    contexts = []
    val = meta["val_aggregate"]
    for row in rows:
        kind = row["kind"]
        seed_context = [0, kind, val["grid_sha256"]]
        limit = sum(quota[kind] for quota in REHEARSAL_QUOTAS.values())
        index, = (i for i in range(limit) if digest([ORIGIN, *seed_context, i]) == row["family_id"])
        prompt = json.loads(row["messages"][-1]["content"])
        selected = [entries[item["entry_id"]] for item in prompt["retrieved"]]
        if [entry.prompt_data() for entry in selected] != prompt["retrieved"]:
            raise GateError("Frozen retrieval context mismatch")
        classes = tuple(sorted({str(entry.category_id) for entry in selected}))
        scene = _scene(int(digest([*seed_context, index])[:16], 16), index, classes, val)
        if summarize(scene) != prompt["observation"]:
            raise GateError("Reconstructed observation differs from the frozen prompt")
        scene["bundle_id"] = str(uuid5(NAMESPACE_URL, "urn:nova508:rehearsal-e:" + row["qa_id"]))
        scene.pop("representative_frames")
        contexts.append({"case_id": row["qa_id"], "arm": "sft_rag" if selected else "sft_no_rag",
                         "bundle": scene, "retrieval": [dict(entry.reference(), text=entry.text, kind=entry.kind)
                                                        for entry in selected],
                         "observation_texts": [prompt["text_summary"], prompt["observation_rationale"]]})
    write_jsonl(output, contexts)


def checked_run(root: Path) -> tuple[dict, dict]:
    sums = root / "SHA256SUMS"
    check_file(sums, RUN_SUMS_SHA)
    pins = {}
    for line in sums.read_text().splitlines():
        pin, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or str(path) != name or name in pins:
            raise GateError("Invalid run-e artifact path")
        pins[name] = pin
    for name in ("TRAINING.json", "QUANTIZATION.json", "PROMPT.json"):
        check_file(root / name, pins[name])
    train = json.loads((root / "TRAINING.json").read_bytes())
    quant = json.loads((root / "QUANTIZATION.json").read_bytes())
    prompt = json.loads((root / "PROMPT.json").read_bytes())
    if (train["sft_run_id"] != RUN or train["rehearsal"] is not True or train["optimizer_steps"] != 19
            or train["model_id"] != MODEL_ID or train["revision"] != MODEL_REVISION
            or train["prompt_template_sha"] != digest(prompt) or prompt["thinking"] is not False
            or quant["sft_run_id"] != RUN or quant["training_sha256"] != pins["TRAINING.json"]
            or quant["runtime_revision"] != RUNTIME_REVISION or quant["validation_generation"] != "pending"
            or quant["files"]["gguf/model-Q4_K_M.gguf"]["sha256"] != MODEL_SHA):
        raise GateError("Wrong signed rehearsal artifact")
    return pins, train


def capture_gpu(args):
    _offline()
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    if (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
            or "L4" not in torch.cuda.get_device_name(0)):
        raise GateError("L4 BF16 is required for the merged model validation")
    pins, train = checked_run(args.run_artifact)
    _, rows = read_validation(args.dataset)
    with tempfile.TemporaryDirectory(prefix="nova508-eval-model-", dir=args.work) as temporary:
        model_path = Path(temporary)
        names = [name for name in pins if name.startswith("merged/")]
        if not any(name.endswith(".safetensors") for name in names) or "merged/config.json" not in names:
            raise GateError("Run e merged model files missing")
        for name in names:
            target = model_path / PurePosixPath(name).relative_to("merged")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.run_artifact / name, target)
            check_file(target, pins[name])
        access = {"local_files_only": True, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(model_path, fix_mistral_regex=False, **access)
        if (tokenizer.eos_token_id, tokenizer.pad_token_id) != (STOP_IDS[1], STOP_IDS[0]):
            raise GateError("Run e tokenizer stop IDs changed")
        model = Qwen3_5ForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa", **access).to("cuda").eval()
        print(f"L1f_MODEL_READY {torch.cuda.get_device_name(0)} {RUN}", flush=True)

        class FirstToken:
            def __init__(self):
                self.events = []

            def put(self, value):
                self.events.append(monotonic())

            def end(self):
                pass

        with args.capture.open("x", encoding="utf-8") as stream, torch.inference_mode():
            for index, row in enumerate(rows, 1):
                torch.cuda.synchronize()
                started = monotonic()
                rendered = render_qwen(row["messages"])
                encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to("cuda")
                size = encoded.input_ids.shape[-1]
                if size > INPUT_TOKENS:
                    raise GateError(f"Prompt budget exceeded for case {row['qa_id']}")
                observed = FirstToken()
                ids = model.generate(**encoded, do_sample=False, max_new_tokens=OUTPUT_TOKENS,
                                     eos_token_id=list(STOP_IDS), pad_token_id=STOP_IDS[0], streamer=observed)
                torch.cuda.synchronize()
                end = monotonic()
                ids = ids[0, size:].tolist()
                stopped = ids[-1] if ids and ids[-1] in STOP_IDS else None
                response_ids = ids[:-1] if stopped is not None else ids
                ttft = (observed.events[1] - started) * 1000 if len(observed.events) > 1 and response_ids else None
                raw = tokenizer.decode(response_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                output = {"case_id": row["qa_id"], "raw": raw, "returncode": 0 if stopped is not None else 4,
                          "prompt_tokens": size, "tokens": len(response_ids), "stop_token": stopped,
                          "ttft_ms": ttft, "latency_ms": math.ceil((end - started) * 1000),
                          "engine": "transformers_merged_bf16_l4", "prompt_template_sha": train["prompt_template_sha"]}
                stream.write(json.dumps(output, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"L1f_GEN {index}/50 tokens={len(response_ids)} ms={output['latency_ms']}", flush=True)


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "p50": None, "p95": None}

    def percentile(fraction):
        position = (len(values) - 1) * fraction
        a, b = math.floor(position), math.ceil(position)
        return round(values[a] + (values[b] - values[a]) * (position - a), 4)

    return {"n": len(values), "p50": percentile(.50), "p95": percentile(.95)}


def score(args):
    pins, train = checked_run(args.run_artifact)
    _, rows = read_validation(args.dataset)
    contexts, captures = map(rows_jsonl, (args.context, args.capture))
    expected = [row["qa_id"] for row in rows]
    if any([row["case_id"] for row in source] != expected for source in (contexts, captures)):
        raise GateError("Scoring inputs must match all frozen validation rows in order")
    check_file(args.scorer, SCORER_SHA)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    checked = []
    controls = []
    raw_json = exact = 0
    engine, = {item["engine"] for item in captures}
    is_q4 = engine == "llama_cpp_q4_mac_cpu"
    if not is_q4 and engine != "transformers_merged_bf16_l4":
        raise GateError("Unknown validation capture engine")
    asset_sha = MODEL_SHA if is_q4 else digest({name: sha for name, sha in pins.items() if name.startswith("merged/")})
    # Q1's v1 envelope requires this field. For a BF16 capture use the actual merged-inventory digest.
    generator = {"model_id": MODEL_ID, "gguf_sha256": asset_sha, "sft_run_id": RUN,
                 "prompt_template_sha": train["prompt_template_sha"]}
    timestamp = datetime.now(UTC).isoformat()
    for row, context, capture in zip(rows, contexts, captures, strict=True):
        try:
            parse(capture["raw"].encode())
            # Preserve JSON numeric types in the scorer input, including malformed answer values.
            answer = json.loads(capture["raw"])
            raw_json += 1
        except StrictFailure:
            answer = None
        reference = row["answer"]
        exact += int(answer == reference and capture["returncode"] == 0)
        transport = {"bundle_id": context["bundle"]["bundle_id"], "generator": generator,
                     "retrieved": [{key: item[key] for key in REF_KEYS} for item in context["retrieval"]],
                     "latency_ms": capture["latency_ms"], "generated_at": timestamp,
                     "status": "ok" if context["retrieval"] else "no_kb_hit"}
        structurally_valid = isinstance(answer, dict) and set(answer) == ANSWER_KEYS
        if capture["returncode"] == 0 and structurally_valid:
            output = {**transport, **answer}
        elif not structurally_valid and answer is None:
            output = capture["raw"]
        else:
            output = None
        measured = {"tokens": capture["tokens"]}
        if capture["ttft_ms"] is not None:
            measured["ttft_ms"] = capture["ttft_ms"]
        checked.append({**context, "output": output, "metrics": measured})
        controls.append({**context, "output": {**transport, **reference}})

    reports = {}
    for label, cases in (("generated", checked), ("gold_control", controls)):
        inputs = args.output / f"{label}.scorer-input.jsonl"
        write_jsonl(inputs, cases)
        result = subprocess.check_output([str(args.scorer_python), "-B", str(args.scorer),
                                          "--schema", str(SCHEMA), str(inputs)], timeout=120)
        reports[label] = json.loads(result)
        write_new_json(args.output / f"{label}.score.json", reports[label])

    scored = reports["generated"]["rows"]
    control = reports["gold_control"]["rows"]
    valid = [row for row in scored if row["schema_ok"]]

    def only_frames_missing(row):
        return set(row.get("missing_counts", [])) <= {"detection_frames"}

    tokps = [(item["tokens"] - 1) * 1000 / (item["latency_ms"] - item["ttft_ms"])
             for item in captures if item["ttft_ms"] is not None and item["tokens"] >= 2
             and item["latency_ms"] > item["ttft_ms"]]
    receipt = {"schema": "nova508.report6.rehearsal-generation-validation.v1", "run_id": RUN,
               "validation_generation": "complete", "scope": "internal_rehearsal_only", "engine": engine,
               "rows": 50, "run_sums_sha256": RUN_SUMS_SHA, "dataset_sha256": DATASET_SHA,
               "scorer_sha256": SCORER_SHA, "context_sha256": file_sha256(args.context),
               "capture_sha256": file_sha256(args.capture), "gguf_sha256": MODEL_SHA if is_q4 else None,
               "inference_asset_sha256": asset_sha,
               "scorer_asset_field": "gguf_file" if is_q4 else "merged_inventory_digest",
               "raw_json_valid": raw_json, "v1_schema_valid": len(valid), "exact_gold": exact,
               "strict_b_pass": sum(row["passed"] for row in scored),
               "terminated": sum(item["returncode"] == 0 for item in captures),
               "requested_counts_correct": sum(only_frames_missing(row) and "count_mismatch" not in row["issues"]
                                               for row in valid),
               "forbidden_claim_free": sum(not FORBIDDEN.intersection(row["issues"]) for row in valid),
               "citation_checks_pass": sum(not CITATION.intersection(row["issues"]) for row in valid),
               "generated_frame_count_missing": sum("detection_frames" in row.get("missing_counts", [])
                                                    for row in valid),
               "gold_control_strict_pass": sum(row["passed"] for row in control),
               "gold_control_frame_count_missing": sum("detection_frames" in row.get("missing_counts", [])
                                                       for row in control),
               "axis_evaluable": len(valid), "response_chars": distribution([len(row["raw"]) for row in captures]),
               "output_tokens": distribution([item["tokens"] for item in captures]),
               "ttft_ms": distribution([item["ttft_ms"] for item in captures if item["ttft_ms"] is not None]),
               "latency_ms": distribution([item["latency_ms"] for item in captures]),
               "decode_tokens_per_second": distribution(tokps)}
    path = args.output / "VALIDATION_GENERATION.json"
    write_new_json(path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    commands = {
        "prepare": (("dataset", "source-table", "output"), lambda args: build_context(args.dataset, args.source_table,
                                                                                      args.output)),
        "generate": (("dataset", "run-artifact", "work", "capture"), capture_gpu),
        "score": (("dataset", "run-artifact", "context", "capture", "output", "scorer", "scorer-python"), score),
    }
    for name, (flags, function) in commands.items():
        command = sub.add_parser(name)
        for flag in flags:
            command.add_argument(f"--{flag}", type=Path, required=True)
        command.set_defaults(run=function)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

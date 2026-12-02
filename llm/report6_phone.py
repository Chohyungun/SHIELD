"""L1 실모델 운영 프로필, 사전 임베딩 자산과 호스트 참조 진입점."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import monotonic_ns
from uuid import NAMESPACE_URL, UUID, uuid5

from llm.approval import GateError, file_sha256, write_new_json
from llm.report6 import (
    CLASSES,
    DIMENSION,
    EMBEDDING_MODEL_ID,
    EMBEDDING_REVISION,
    FRAME_COUNT_PROFILE,
    MODEL_ID,
    MODEL_REVISION,
    RUNTIME_REVISION,
    SYSTEM,
    Entry,
    _norm,
    approved_entries,
    digest,
    document_for,
    generate_explanation,
    render_qwen,
    sha,
)
from llm.report6_sft import CONTRACT_SHA, check_file
from llm.statement_validation_r2 import StrictFailure, parse

CALL_VERSION = "nova508.llm.report6-call.v1"
ASSET_VERSION = "nova508.llm.report6-assets.v1"
CLASS_MAP_VERSION = "e02-scratch-flaking-nc2-v1"
DETECTOR_SHA256 = "0c5fe5694e04d6309d00e7f9293c741dc78f4ac85b67a41ba290c116b8151f1f"
EMBEDDING_GGUF_SHA256 = "08fbd4cc048be9b4acf284b4caded20d0fe8a9422106a11e102a18d55d58896f"
BUNDLE_NAMESPACE = uuid5(NAMESPACE_URL, "urn:nova508:inspection-bundle:v1")
PRODUCTION = "production"
REHEARSAL = "internal_rehearsal"
VECTOR = struct.Struct("<" + "f" * DIMENSION)
ASSETS = {"generation": "model-Q4_K_M.gguf", "embedding": "embedding-Q4_K_M.gguf",
          "entries": "entries.json", "vectors": "vectors.f32", "prompt": "PROMPT.json",
          "model_license": "QWEN-LICENSE.txt", "embedding_license": "EMBEDDING-LICENSE.txt",
          "runtime_license": "LLAMACPP-LICENSE.txt"}


def decode_json(raw: bytes) -> dict:
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise GateError("JSON 키 중복")
        return result

    def nonfinite(value):
        raise GateError(f"비유한 JSON 상수: {value}")

    result = json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)
    if not isinstance(result, dict):
        raise GateError("JSON 객체 필요")
    return result


def load_json(path: Path) -> dict:
    return decode_json(path.read_bytes())


def native(binary: Path, operation: str, model: Path, text: str,
           *, timeout: float) -> bytes:
    with tempfile.TemporaryDirectory(prefix="nova508-report6-") as name:
        path = Path(name) / "input"
        path.write_bytes(text.encode("utf-8"))
        result = subprocess.run([str(binary.resolve()), operation, str(model.resolve()), str(path)],
                                capture_output=True, timeout=timeout, check=False)
    if result.returncode != 0:
        raise GateError(f"native {operation} 종료 코드 {result.returncode}")
    return result.stdout


def embedding(binary: Path, model: Path, text: str, timeout: float = 30) -> tuple:
    raw = native(binary, "embed", model, text, timeout=timeout)
    if len(raw) != VECTOR.size:
        raise GateError("임베딩 응답 크기 불일치")
    vector = VECTOR.unpack(raw)
    _norm(vector)
    return vector


def _check_prompt(prompt: dict, expected: str) -> None:
    if (digest(prompt) != expected or prompt.get("system") != SYSTEM
            or prompt.get("thinking") is not False or prompt.get("prompt_profile") not in (None, FRAME_COUNT_PROFILE)):
        raise GateError("프롬프트 핀 불일치")


def build_assets(args) -> None:
    check_file(args.training, args.training_sha256)
    check_file(args.quantization, args.quantization_sha256)
    check_file(args.native, args.native_sha256)
    check_file(args.embedding, EMBEDDING_GGUF_SHA256)
    training, quantization = load_json(args.training), load_json(args.quantization)
    rehearsal = args.internal_rehearsal
    if (training["schema"] != "nova508.report6.sft.v1"
            or training["model_id"] != MODEL_ID or training["revision"] != MODEL_REVISION
            or training["sft_adapter_rank"] != 16
            or training["rehearsal"] is not rehearsal
            or quantization["rehearsal"] is not rehearsal
            or training["sft_run_id"].startswith("rehearsal-") is not rehearsal
            or quantization["schema"] != "nova508.report6.quantization.v1"
            or quantization["runtime_revision"] != RUNTIME_REVISION
            or quantization["model_id"] != MODEL_ID or quantization["revision"] != MODEL_REVISION
            or quantization["mmproj"] is not False or quantization["mtp"] is not False
            or quantization["quantization"] != "Q4_K_M"
            or quantization["sft_run_id"] != training["sft_run_id"]
            or quantization["training_sha256"] != args.training_sha256):
        raise GateError("정식 SFT 및 양자화 실행 기록 불일치")
    model_sha = quantization["files"]["gguf/model-Q4_K_M.gguf"]["sha256"]
    check_file(args.generation, model_sha)
    prompt = load_json(args.prompt)
    _check_prompt(prompt, training["prompt_template_sha"])
    if rehearsal:
        if (training["epochs"] not in (1, 2)
                or training["optimizer_steps"] != 19 * training["epochs"]
                or training["processed_examples"] != 300 * training["epochs"]
                or args.knowledge is not None or args.knowledge_permissions is not None):
            raise GateError("리허설 산출물 원장 또는 미검수 지식표 배포 시도")
        # Model connection is testable with no scope; only synthetic entries reach this APK.
        entries = [Entry(int(key), kind, "SYN-REHEARSAL", "1", None,
                         "리허설 합성 시험편",
                         f"합성 {CLASSES[key]}의 {kind} 연결 확인용 문장입니다.",
                         "synthetic_rehearsal_only")
                   for key in CLASSES for kind in ("cause", "action")]
        minimum = -1.0
    else:
        if (training["optimizer_steps"] != 99 or training["processed_examples"] != 1575
                or training["epochs"] != 3 or not args.knowledge or not args.knowledge_permissions
                or args.minimum is None):
            raise GateError("검수된 정식 학습 원장 및 지식표 필요")
        check_file(args.knowledge_permissions, args.knowledge_permissions_sha256)
        entries = approved_entries(args.knowledge, load_json(args.knowledge_permissions), "phone")
        if {(e.category_id, e.kind) for e in entries} != {
            (302, "cause"), (302, "action"), (303, "cause"), (303, "action")
        }:
            raise GateError("두 클래스 모두 원인·조치의 검수/배포 승인 근거가 필요함")
        minimum = args.minimum
    entries.sort(key=lambda row: row.entry_id)
    if not -1 <= minimum <= 1:
        raise GateError("검증 자료로 동결한 코사인 최소 점수 필요")

    assets = args.out
    assets.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    licenses = root / "configs/llm/approvals/licenses"
    inputs = {"generation": args.generation, "embedding": args.embedding, "prompt": args.prompt,
              "model_license": licenses / "Qwen3.5-2B-LICENSE.txt",
              "embedding_license": licenses / "Apache-2.0.txt",
              "runtime_license": licenses / "llama.cpp-LICENSE.txt"}
    for role, source in inputs.items():
        shutil.copyfile(source, assets / ASSETS[role])
    write_new_json(assets / ASSETS["entries"], {
        "entries": [dict(asdict(row), entry_id=row.entry_id) for row in entries],
    })
    with (assets / ASSETS["vectors"]).open("xb") as out:
        for entry in entries:
            values = embedding(args.native, assets / ASSETS["embedding"], document_for(entry))
            out.write(VECTOR.pack(*values))
    write_new_json(assets / "MANIFEST.json", {
        "schema": ASSET_VERSION, "contract_sha256": CONTRACT_SHA,
        "runtime_revision": RUNTIME_REVISION, "detector_sha256": DETECTOR_SHA256,
        "class_map_version": CLASS_MAP_VERSION, "class_ids": list(CLASSES),
        "mode": REHEARSAL if rehearsal else PRODUCTION,
        "min_cosine": minimum, "vector_format": "float32-le", "dimension": DIMENSION,
        "rows": len(entries), "embedding_model_id": EMBEDDING_MODEL_ID,
        "embedding_revision": EMBEDDING_REVISION, "embedding_pooling": "last",
        "embedding_eos": 151645, "embedding_normalize": "L2",
        "generation_revision": MODEL_REVISION,
        "generation": {"model_id": MODEL_ID, "sft_run_id": training["sft_run_id"],
                       "gguf_sha256": model_sha, "prompt_template_sha": training["prompt_template_sha"]},
        "knowledge_sha256": None if rehearsal else file_sha256(args.knowledge),
        "permissions_sha256": None if rehearsal else args.knowledge_permissions_sha256,
        "training_sha256": args.training_sha256, "quantization_sha256": args.quantization_sha256,
        "validated_retrieval_sha256": None if rehearsal else sha(args.retrieval_validation_sha256),
        "asset_files": {role: file_sha256(assets / name) for role, name in ASSETS.items()},
    })
    print(file_sha256(assets / "MANIFEST.json"))


def load_assets(root: Path, expected_manifest: str, *, mode: str) -> tuple[dict, list[Entry], dict]:
    manifest = root / "MANIFEST.json"
    check_file(manifest, expected_manifest)
    data = load_json(manifest)
    if (data["schema"] != ASSET_VERSION or data["contract_sha256"] != CONTRACT_SHA
            or data["runtime_revision"] != RUNTIME_REVISION
            or data["generation_revision"] != MODEL_REVISION
            or data["detector_sha256"] != DETECTOR_SHA256
            or data["class_map_version"] != CLASS_MAP_VERSION or data["class_ids"] != list(CLASSES)
            or data["mode"] != mode or mode not in (PRODUCTION, REHEARSAL)
            or data["generation"]["sft_run_id"].startswith("rehearsal-") != (mode == REHEARSAL)
            or data["dimension"] != DIMENSION or data["vector_format"] != "float32-le"
            or data["embedding_model_id"] != EMBEDDING_MODEL_ID
            or data["embedding_revision"] != EMBEDDING_REVISION or data["embedding_eos"] != 151645
            or data["embedding_pooling"] != "last" or data["embedding_normalize"] != "L2"
            or data["asset_files"]["embedding"] != EMBEDDING_GGUF_SHA256
            or data["asset_files"]["generation"] != data["generation"]["gguf_sha256"]
            or set(data["asset_files"]) != ASSETS.keys()):
        raise GateError("운영 매니페스트 고정값 불일치")
    for role, name in ASSETS.items():
        check_file(root / name, data["asset_files"][role])
    _check_prompt(load_json(root / ASSETS["prompt"]), data["generation"]["prompt_template_sha"])
    entries = []
    for record in load_json(root / ASSETS["entries"])["entries"]:
        expected = record.pop("entry_id")
        row = Entry(**record)
        if (row.entry_id != expected or str(row.category_id) not in CLASSES
                or row.kind not in ("cause", "action")):
            raise GateError("지식표 ID/클래스/종류 오류")
        entries.append(row)
    ids = [row.entry_id for row in entries]
    if ids != sorted(set(ids)) or len(ids) != data["rows"]:
        raise GateError("지식표 행 수·순서 또는 중복 오류")
    raw = (root / ASSETS["vectors"]).read_bytes()
    if len(raw) != len(ids) * VECTOR.size:
        raise GateError("색인 행 수 오류")
    vectors = dict(zip(ids, VECTOR.iter_unpack(raw), strict=True))
    for row in vectors.values():
        _norm(row)
    return data, entries, vectors


def check_request(request: dict, raw_bundle: bytes, manifest_sha: str) -> dict:
    if (set(request) != {"schema_version", "request_id", "asset_manifest_sha256",
                         "class_map_version", "detector_sha256", "bundle_sha256",
                         "verified_scope_ids", "mode"}
            or str(UUID(request["request_id"])) != request["request_id"]
            or request["schema_version"] != CALL_VERSION or request["mode"] not in (PRODUCTION, REHEARSAL)
            or request["asset_manifest_sha256"] != manifest_sha
            or request["class_map_version"] != CLASS_MAP_VERSION
            or request["detector_sha256"] != DETECTOR_SHA256
            or request["bundle_sha256"] != file_digest(raw_bundle)):
        raise GateError("L1 실모델 호출의 요청/자산 핀 불일치")
    scopes = request["verified_scope_ids"]
    if (not isinstance(scopes, list) or any(not isinstance(x, str) or not x for x in scopes)
            or len(scopes) != len(set(scopes))):
        raise GateError("현장 확인 범위 ID 목록 오류")
    bundle = decode_json(raw_bundle)
    events = bundle["event_ids"]
    if (bundle["schema_version"] != "nova508.inspection_bundle.v1"
            or bundle["data_origin"] != "own_capture"
            or bundle["capture_source"] != "phone_camera_handheld"
            or bundle["class_map_version"] != CLASS_MAP_VERSION
            or bundle["model_sha"] != DETECTOR_SHA256
            or any(not isinstance(event, str) or str(UUID(event)) != event for event in events)
            or not events or len(events) != len(set(events))
            or len(events) != bundle["detection_frames"]
            or bundle["bundle_id"] != str(uuid5(BUNDLE_NAMESPACE, f"{bundle['session_id']}/{events[0]}"))):
        raise GateError("직접 촬영 E02 운영 묶음 계약 불일치")
    return bundle


def file_digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def invoke(args) -> None:
    call = load_json(args.request)
    bundle = check_request(call, args.bundle.read_bytes(), sha(args.manifest_sha256))
    data, entries, vectors = load_assets(args.assets, args.manifest_sha256, mode=call["mode"])
    check_file(args.native, args.native_sha256)
    if args.out.exists() or args.audit.exists():
        raise GateError("새 설명 결과·감사 파일 필요")
    by_scope = {row.scope_id for row in entries}
    scopes = set(call["verified_scope_ids"])
    if not scopes <= by_scope:
        raise GateError("지원하지 않는 적용 범위")
    # 30+90초의 기술 상한. Android는 같은 C ABI의 취소 callback을 연결한다.
    def run_embed(value):
        try:
            return embedding(args.native, args.assets / ASSETS["embedding"], value)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("임베딩 시간 초과") from exc

    def run_generate(messages):
        try:
            return native(args.native, "generate", args.assets / ASSETS["generation"],
                          render_qwen(messages), timeout=90)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("생성 시간 초과") from exc

    def audit(raw, status):
        if raw is not None:
            with args.audit.with_suffix(".raw.json").open("xb") as stream:
                stream.write(raw)
        write_new_json(args.audit, {"request_id": call["request_id"], "status": status,
                                    "first_raw_sha256": file_digest(raw) if raw is not None else None})

    prompt_profile = load_json(args.assets / ASSETS["prompt"]).get("prompt_profile")
    result = generate_explanation(bundle, scopes, entries, vectors, minimum=data["min_cosine"],
                                  embed=run_embed, generate=run_generate,
                                  generator=data["generation"], audit=audit,
                                  include_detection_frames=prompt_profile == FRAME_COUNT_PROFILE)
    if call["mode"] == REHEARSAL:
        write_new_json(args.out, {"rehearsal": True, "transport_allowed": False, "explanation": result})
    else:
        write_new_json(args.out, result)


def probe(args) -> None:
    from collections import Counter

    from llm.report6_data import QUOTAS, rows_jsonl

    check_file(args.native, args.native_sha256)
    check_file(args.validation, args.validation_sha256)
    check_file(args.quantization, args.quantization_sha256)
    quantization = load_json(args.quantization)
    if (quantization["runtime_revision"] != RUNTIME_REVISION
            or quantization["model_id"] != MODEL_ID or quantization["revision"] != MODEL_REVISION
            or quantization["rehearsal"] is not False):
        raise GateError("정식 F16/Q4 양자화 원장이 필요")
    for name in ("model-F16.gguf", "model-Q4_K_M.gguf"):
        check_file(args.quantization.parent / "gguf" / name,
                   quantization["files"]["gguf/" + name]["sha256"])
    rows = rows_jsonl(args.validation)
    if (Counter(row["kind"] for row in rows) != QUOTAS["validation"]
            or any(row.get("rehearsal", False) is not False for row in rows)):
        raise GateError("동결 검증 75쌍과 유형별 대표 3쌍 필요")
    ordered = sorted(rows, key=lambda row: row["qa_id"])
    cases = [row for kind in QUOTAS["validation"]
             for row in [r for r in ordered if r["kind"] == kind][:3]]
    results = []
    args.out.mkdir(parents=True, exist_ok=False)
    for case in cases:
        expected_ids = {r["entry_id"] for k in ("causes", "actions") for r in case["answer"][k]}
        for variant in ("F16", "Q4_K_M"):
            started = monotonic_ns()
            row = {"qa_id": case["qa_id"], "kind": case["kind"], "variant": variant,
                   "exact": False, "expected_ids": sorted(expected_ids)}
            try:
                raw = native(args.native, "generate",
                             args.quantization.parent / "gguf" / f"model-{variant}.gguf",
                             render_qwen(case["messages"]), timeout=90)
                with (args.out / f"{case['qa_id']}-{variant}.raw").open("xb") as stream:
                    stream.write(raw)
                row["raw_sha256"] = file_digest(raw)
                found = re.findall(r"합격입니다|불합격입니다|안전합니다|원인으로 확정|두께는\s*[0-9]",
                                   raw.decode("utf-8", errors="replace"))
                row["forbidden_claim_hits"] = found
                actual = parse(raw)
                used = {r["entry_id"] for k in ("causes", "actions") for r in actual[k]}
                row.update(exact=actual == case["answer"], used_ids=sorted(used),
                           usable_ids=sorted(used & expected_ids))
            except (GateError, StrictFailure, subprocess.TimeoutExpired, KeyError, TypeError) as exc:
                row["error"] = type(exc).__name__
            row["latency_ms"] = (monotonic_ns() - started) // 1_000_000
            results.append(row)
    write_new_json(args.out / "VALIDATION.json", {
        "schema": "nova508.llm.report6-quantized-probe.v1",
        "validation_sha256": args.validation_sha256, "quantization_sha256": args.quantization_sha256,
        "exact": {variant: sum(row["variant"] == variant and row["exact"] for row in results)
                  for variant in ("F16", "Q4_K_M")},
        "total_per_model": len(cases), "rows": results,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    build = sub.add_parser("build")
    for name in ("native", "embedding", "generation", "prompt", "training", "quantization", "out"):
        build.add_argument("--" + name, type=Path, required=True)
    for name in ("knowledge", "knowledge-permissions"):
        build.add_argument("--" + name, type=Path)
    for name in ("native", "training", "quantization"):
        build.add_argument("--" + name + "-sha256", required=True)
    build.add_argument("--knowledge-permissions-sha256")
    build.add_argument("--retrieval-validation-sha256")
    build.add_argument("--minimum", type=float)
    build.add_argument("--internal-rehearsal", action="store_true")
    build.set_defaults(run=build_assets)
    run = sub.add_parser("invoke")
    for name in ("native", "assets", "request", "bundle", "out", "audit"):
        run.add_argument("--" + name, type=Path, required=True)
    for name in ("manifest", "native"):
        run.add_argument("--" + name + "-sha256", required=True)
    run.set_defaults(run=invoke)
    validation = sub.add_parser("probe")
    for name in ("native", "validation", "quantization", "out"):
        validation.add_argument("--" + name, type=Path, required=True)
    for name in ("native", "validation", "quantization"):
        validation.add_argument("--" + name + "-sha256", required=True)
    validation.set_defaults(run=probe)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

"""[합성] New-case observations and journal checks; expected values are never read."""
from __future__ import annotations

import copy
import importlib
import json
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from llm import knowledge_adapter_r2 as ka
from llm import s1_phone_contract_v02 as v02
from llm import s1_phone_contract_v04 as v04
from llm import statement_adapter_r2 as adapter
from llm import statement_validation_r2 as validation
from llm.knowledge_adapter import StrictFailure, encoded, sha

CHECKS = ("json", "schema", "references", "semantic_support")


def result(action):
    try:
        value = action()
        return {"valid": True, "primary_code": None, "stage": None}, value
    except StrictFailure as exc:
        return {"valid": False, "primary_code": exc.code, "stage": exc.stage}, None


def run_attempt(root, controls, raw, folder, edition):
    art = {k: (root / p).read_bytes() for k, p in controls["artifact_files"].items()}
    req = json.loads(art["request"])
    port = edition._ports(root)["e01"][1]
    journal = adapter.AttemptJournal(folder)
    original_write = journal.write
    if controls.get("write_fault"):
        def broken_write(directory, name, content):
            if name == controls["write_fault"]:
                raise OSError("[합성] 저장 장애")
            return original_write(directory, name, content)
        journal.write = broken_write
    polls = iter([False, True] if controls.get("cancel") else [])
    with ExitStack() as stack:
        if controls.get("fault"):
            def broken(*args, trace, **kwargs):
                n = controls["phase"]
                trace.update({key: "passed" if i < n else "failed" if i == n else "not_run"
                              for i, key in enumerate(CHECKS)})
                if controls["fault"] == "StrictFailure":
                    raise StrictFailure("INPUT_INVALID", controls["reason"], stage="validation")
                kinds = {t.__name__: t for t in (RuntimeError, ValueError, RecursionError, TimeoutError, MemoryError, InterruptedError)}
                raise kinds[controls["fault"]]("[합성] 검증 내부 장애")
            stack.enter_context(patch.object(adapter, "validate", broken))
        if controls.get("serialize_once"):
            original_encode, calls = adapter._encode_validation, []
            def serialize(document):
                calls.append(1)
                if len(calls) == 1:
                    raise UnicodeError("[합성] 직렬화 장애")
                return original_encode(document)
            stack.enter_context(patch.object(adapter, "_encode_validation", serialize))
        record = adapter.analyze(request_id=req["request_id"], request_raw=art["request"],
            snapshot_raw=art["snapshot"], kb=port, policy=(root / "app_e01/policy.json").read_bytes(),
            policy_sha256=sha((root / "app_e01/policy.json").read_bytes()),
            support=frozenset(tuple(row) for row in json.loads((root / "app_e01/support_e01.json").read_bytes())),
            journal=journal, generator=lambda _: (raw, controls.get("finish", "stop")),
            token_counter=lambda _: 10, cancelled=lambda: next(polls, False))
    return record, folder / req["request_id"], art


def runtime_result(record, folder, raw, controls):
    error = record["errors"][0] if record["errors"] else None
    validation_file = folder / "VALIDATION.json"
    audit = json.loads((folder / "ATTEMPT.json").read_bytes()) == record
    for prefix, file in (("raw_output", "RAW_OUTPUT.bin"), ("prompt", "PROMPT.bin"),
                         ("retrieval_result", "RETRIEVAL.json"), ("validation", "VALIDATION.json")):
        p = folder / file
        audit &= (sha(p.read_bytes()) if p.exists() else None) == record[prefix + "_sha256"]
    if validation_file.exists():
        doc = json.loads(validation_file.read_bytes())
        audit &= doc["checks"] == record["validation_checks"] and doc["errors"] == record["errors"]
        audit &= doc["valid"] == record["first_output_valid"]
    reason = error["reason"] if error else ""
    try:
        reason.encode("utf-8")
        safe = True
    except UnicodeError:
        safe = False
    detail = reason if error and (error["code"] == "DUPLICATE_JSON_KEY" or controls.get("fault") == "StrictFailure") else None
    return {"valid": record["first_output_valid"], "primary_code": error["code"] if error else None,
            "stage": error["stage"] if error else None, "raw_validity": record["raw_validity"],
            "checks": [record["validation_checks"][k] for k in CHECKS], "draft_present": record["draft"] is not None,
            "raw_preserved": (folder / "RAW_OUTPUT.bin").read_bytes() == raw, "audit_integrity": audit,
            "validation_present": validation_file.exists(), "reason_safe": safe,
            "postcheck_reason": reason == "검사 뒤 구성 실패", "error_detail": detail,
            "generation_state": record["generation_state"]}


def make_record(record, folder, artifacts, template, tamper=None):
    doc = copy.deepcopy(template)
    names = {"raw_output": "RAW_OUTPUT.bin", "prompt": "PROMPT.bin", "retrieval": "RETRIEVAL.json",
             "attempt": "ATTEMPT.json", "validation": "VALIDATION.json"}
    for key, filename in names.items():
        artifacts[key] = (folder / filename).read_bytes()
    if tamper in ("not_assessed", "trace"):
        attempt = json.loads(artifacts["attempt"])
        if tamper == "not_assessed":
            attempt["raw_validity"] = "not_assessed"
        else:
            attempt["validation_checks"] = {"json": "failed", "schema": "passed", "references": "not_run", "semantic_support": "not_run"}
        artifacts["attempt"] = encoded(attempt)
    for key in names:
        doc[key] = v02.artifact_ref(key, artifacts[key])
    if tamper == "ref_hash":
        doc["validation"]["sha256"] = "0" * 64
    doc["validator_artifact_sha256"] = json.loads(artifacts["validation"])["validator_sha256"]
    return encoded(doc), artifacts


def provenance(root, ctl, edition):
    identity = edition.loader()
    operation = ctl["operation"]
    kb, _port = edition._ports(root)["e01"]
    def act():
        if operation == "r2_port":
            new = ka.KnowledgeAdapter.from_validated(kb, expected_manifest_sha256=kb.manifest_sha256,
                                                    policy=edition.APPROVAL, loader=identity)
            ret = new.retrieve(request_id="22222222-2222-4222-8222-222222222222", category_ids={302}, context={})
            pin = json.loads(identity.pin_raw)
            expected = (pin["loader_profile"] + ";oracle=" + pin["oracle_commit"] + ";release=" + identity.release_commit
                        + ";profile_sha256=" + sha(identity.pin_raw) + ";type=Selection")
            return ret["retrieval_config"]["scope_authority"] == expected
        if operation == "old_port":
            module = importlib.import_module(identity.module.__package__ + ".knowledge_v1")
            old = module.load_knowledge_v1(root / "bundles/e01", kb.manifest_sha256, edition.APPROVAL, "phone_distribution", True)
            ka.KnowledgeAdapter.from_validated(old, expected_manifest_sha256=kb.manifest_sha256,
                                             policy=edition.APPROVAL, loader=identity)
            return True
        if operation in ("unsupported_profile", "bad_profile_pin", "bad_source_pin"):
            pin = copy.deepcopy(identity.pin)
            if operation == "unsupported_profile":
                pin["loader_profile"] = "nova508.knowledge-loader.unsupported"
            elif operation == "bad_profile_pin":
                pin["oracle_commit"] = "0" * 40
            else:
                pin["source_files"]["server/report/knowledge_v1_r2.py"]["sha256"] = "0" * 64
            raw = encoded(pin)
            replace(identity, pin_raw=raw, expected_pin_sha256=identity.expected_pin_sha256 if operation == "bad_profile_pin" else sha(raw)).verify_sources()
            return True
        if operation == "old_retrieval_pin":
            control = json.loads((root / ctl["admission_controls"]).read_bytes())
            pins = copy.deepcopy(control["trusted_pins"])
            pins["retrieval_pin"]["config_sha256"] = "0be0c8df7ae63752d4dd77e7ff34f114c63b702915a90c8a114751185608e12a"
            v04.admit((root / ctl["admission_call"]).read_bytes(),
                artifacts={k: (root / p).read_bytes() for k, p in control["artifact_files"].items()},
                trusted_pins=pins, class_map=edition.class_map_of(control["class_map"]), used_request_ids=frozenset())
            return True
        if operation == "query_surrogate":
            try:
                kb.select_domain(302, "check", {"substrate": "\ud800"})
            except Exception as exc:
                if getattr(exc, "code", None):
                    raise StrictFailure(exc.code, str(exc), stage="knowledge") from exc
                raise
            return True
        if operation in ("bundle_depth", "bundle_time"):
            bundle = ctl["d_bundle"]
            identity.load(root / bundle["bundle_dir"], bundle["expected_manifest_sha256"], bundle["approval_policy_ref"],
                          purpose=bundle["purpose"], allow_synthetic=bundle["allow_synthetic"])
            return True
        if operation == "validator_source":
            doc = adapter._validation_document({"request_id":"synthetic", "validation_checks":{}, "errors":[],
                **{key + "_sha256": None for key in ("input", "snapshot", "prompt", "raw_output", "retrieval_result", "policy", "support_ledger")}}, valid=False)
            return doc["validator_sha256"] == sha(Path(validation.__file__).read_bytes())
        if operation.startswith("selection_"):
            bundle = operation.removeprefix("selection_")
            current = edition._ports(root)[bundle][0]
            module = importlib.import_module(identity.module.__package__ + ".knowledge_v1")
            old = module.load_knowledge_v1(root / "bundles" / bundle, current.manifest_sha256, edition.APPROVAL, "phone_distribution", True)
            for context in ({}, {"substrate":"SYN-steel"}, {"substrate":"SYN-wood"}):
                for kind in sorted(ka.KINDS):
                    for category in current.manifest["class_map"]["registered_category_ids"]:
                        def project(selection):
                            return encoded({name: [{"area": e.area, "payload": ka.plain(e.payload), "approval": ka.plain(e.approval)}
                                                   for e in getattr(selection, name)] for name in ("eligible", "unknown_scope", "outside_scope")} |
                                           {name: ka.plain(getattr(selection, name)) for name in ("context", "knowledge_version", "manifest_sha256", "scope_issues")})
                        if project(current.select_domain(category, kind, context)) != project(old.select_domain(category, kind, context)):
                            return False
            return True
        raise ValueError("unknown provenance operation")
    observation, invariant = result(act)
    return {**observation, "invariant": invariant}


def run_case(case, root, edition):
    root = Path(root)
    read = lambda k: (root / case["inputs"][k]).read_bytes()
    layer = case["layer"]
    if layer == "core_parse":
        return result(lambda: validation.parse(read("raw")))[0]
    ctl = json.loads(read("controls"))
    if layer == "core_provenance":
        return provenance(root, ctl, edition)
    if layer == "core_edition":
        record = json.loads((root / ctl["record_template"]).read_bytes())
        artifacts = {k: (root / p).read_bytes() for k, p in ctl["artifact_files"].items()}
        reader = v04
        if ctl["operation"] == "old_to_new":
            record.update(schema_version=v02.RECORD_VERSION, validator_contract_ref="L:b23d8dc")
        elif ctl["operation"] == "new_to_old":
            reader = v02
        else:
            record["validator_contract_ref"] = "L:b23d8dc"
        return result(lambda: reader.validate_local_record(encoded(record), artifacts=artifacts))[0]
    raw = read("raw")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            record, folder, artifacts = run_attempt(root, ctl, raw, Path(tmp), edition)
        except OSError as exc:
            if layer != "core_storage":
                raise
            req = json.loads((root / ctl["artifact_files"]["request"]).read_bytes())
            folder = Path(tmp) / req["request_id"]
            return {"raised": type(exc).__name__, "returned": False,
                    "raw_preserved": (folder / "RAW_OUTPUT.bin").read_bytes() == raw,
                    "failed_file_absent": not (folder / ctl["write_fault"]).exists()}
        if layer == "core_storage":
            return {"raised": None, "returned": True, "raw_preserved": True, "failed_file_absent": False}
        if layer == "core_record":
            template = json.loads((root / ctl["record_template"]).read_bytes())
            raw_record, artifacts = make_record(record, folder, artifacts, template, ctl.get("tamper"))
            return result(lambda: v04.validate_local_record(raw_record, artifacts=artifacts))[0]
        return runtime_result(record, folder, raw, ctl)

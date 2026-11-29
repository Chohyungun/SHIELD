"""[합성] Fourth package: pinned sibling core, guarded migration and independent observations."""
from __future__ import annotations

import importlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from llm import s1_phone_cases_p2d as new_cases
from llm import s1_phone_contract as v01
from llm import s1_phone_contract_v02 as v02
from llm import s1_phone_contract_v04 as v04
from llm import s1_phone_expect_p2d as hand
from llm import s1_phone_goldens_v02 as p1
from llm import s1_phone_stub_v03 as stub
from llm.knowledge_adapter import StrictFailure, encoded, sha
from llm.knowledge_adapter_r2 import KnowledgeAdapter, LoaderIdentity
from llm.statement_adapter_r2 import AttemptJournal, analyze
from llm.statement_validation_r2 import request, validate

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "tests/llm/fixtures/s1_phone_p2_v03"
PRIOR_SHA = "f73037603984be84db9ebe841717afd834801f7ec13e8a648c0d4bdf306c8b08"
PROFILE_PATH = "llm/contracts/s1_r2/core_profile_pin.json"
DATASET = "s1-phone-phase2-v0.4"
D_ROOT = "server/knowledge_v1_s1/20261120b/"
APPROVAL = "SYN-S1-1116-fixture-approval-v1"
BUNDLES = ("e01", "logic_jvm")
_LOADER = None
_PORTS = {}


def profile():
    return json.loads((ROOT / PROFILE_PATH).read_bytes())


def verify_core_pin(root=ROOT):
    pin = profile()
    for path, ref in pin["source_files"].items():
        raw = (Path(root) / path).read_bytes()
        if sha(raw) != ref["sha256"] or len(raw) != ref["size_bytes"]:
            raise StrictFailure("BUNDLE_HASH_MISMATCH", "core source pin mismatch", stage="knowledge")
    return pin


def git_bytes(path):
    return subprocess.check_output(["git", "show", profile()["loader"]["release_commit"] + ":" + path], cwd=ROOT)


def materialize_loader(destination):
    destination = Path(destination)
    pin_raw = git_bytes(D_ROOT + "loader_profile_pin.json")
    if sha(pin_raw) != profile()["loader"]["pin_sha256"]:
        raise ValueError("D profile pin mismatch")
    for path, ref in json.loads(pin_raw)["source_files"].items():
        raw = git_bytes(path)
        if sha(raw) != ref["sha256"] or len(raw) != ref["size_bytes"]:
            raise ValueError("D source pin mismatch")
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (destination / "loader_profile_pin.json").write_bytes(pin_raw)
    return destination


def configure(snapshot):
    global _LOADER
    pin = profile()["loader"]
    _LOADER = LoaderIdentity.from_snapshot(snapshot,
        pin_raw=(Path(snapshot) / "loader_profile_pin.json").read_bytes(),
        expected_pin_sha256=pin["pin_sha256"], release_commit=pin["release_commit"])
    _PORTS.clear()
    return _LOADER


def loader():
    if _LOADER is None:
        raise RuntimeError("explicit pinned D snapshot required")
    return _LOADER


def load_ports(folders):
    out = {}
    for name, folder in folders.items():
        digest = sha((folder / "manifest.json").read_bytes())
        kb = loader().load(folder, digest, APPROVAL)
        port = KnowledgeAdapter.from_validated(kb, expected_manifest_sha256=digest,
                                              policy=APPROVAL, loader=loader())
        out[name] = (kb, port)
    return out


def class_map_of(rows):
    return {row["class_index"]: row["category_id"] for row in rows}


def observe(action):
    try:
        value = action()
        return {"valid": True, "primary_code": None, "stage": None}, value
    except StrictFailure as exc:
        return {"valid": False, "primary_code": exc.code, "stage": exc.stage}, None


def without_reasons(errors):
    return [{k: v for k, v in e.items() if k != "reason"} for e in errors]


def pipeline_result(record: dict, folder: Path) -> dict:
    """Comparison block for one analyze run (minispec 16 §6 fields, L7 key presence)."""
    files = sorted(p.name for p in folder.iterdir()) if folder.exists() else []
    projection = {k: v for k, v in record.items() if k != "validation_sha256"}
    projection["errors"] = without_reasons(record["errors"])
    validation = None
    if (folder / "VALIDATION.json").exists():
        doc = json.loads((folder / "VALIDATION.json").read_bytes())
        doc.pop("validator_sha256")
        doc["errors"] = without_reasons(doc["errors"])
        validation = sha(encoded(doc))
    first = record["errors"][0] if record["errors"] else None
    return {
        "valid": record["first_output_valid"],
        "primary_code": first["code"] if first else None,
        "stage": first["stage"] if first else None,
        "generation_state": record["generation_state"],
        "fallback_signal": record["fallback_signal"],
        "raw_validity": record["raw_validity"],
        "finish_reason_present": "finish_reason" in record,
        "finish_reason": record.get("finish_reason"),
        "tokens": record["tokens"],
        "journal_files": files,
        "prompt_sha256": record["prompt_sha256"],
        "raw_output_sha256": record["raw_output_sha256"],
        "retrieval_result_sha256": record["retrieval_result_sha256"],
        "draft_sha256": sha(encoded(record["draft"])) if record["draft"] is not None else None,
        "attempt_projection_sha256": sha(encoded(projection)),
        "validation_projection_sha256": validation,
    }


def run_analyze(*, request_raw, snapshot_raw, port, policy, support_rows, generator, counter,
                cancelled=lambda: False, journal_root: Path):
    req = json.loads(request_raw)
    record = analyze(
        request_id=req["request_id"],
        request_raw=request_raw,
        snapshot_raw=snapshot_raw,
        kb=port,
        policy=policy,
        policy_sha256=sha(policy),
        journal=AttemptJournal(journal_root),
        generator=generator,
        token_counter=counter,
        support=frozenset(tuple(r) for r in support_rows),
        cancelled=cancelled,
    )
    return record, journal_root / req["request_id"]


def scenario_hooks(scenario: dict, raw: bytes):
    """Harness for runtime cases: injected cancel polls, generator behaviour and counter values."""
    polls = iter(scenario.get("cancel", []))
    counts = iter(scenario.get("counts", [10, 10]))
    errors = {"TimeoutError": TimeoutError, "MemoryError": MemoryError,
              "InterruptedError": InterruptedError, "RuntimeError": RuntimeError}

    def generate(_prompt):
        if scenario.get("raise"):
            raise errors[scenario["raise"]]()
        return raw, scenario.get("finish", "stop")

    def counter(_text):
        value = next(counts)
        return value

    return generate, counter, (lambda: next(polls, False))


def retrieval_summary(retrieval):
    if retrieval is None:
        return {"retrieval_sha256": None, "items": None, "excluded": None}
    return {
        "retrieval_sha256": sha(encoded(retrieval)),
        "items": [[e["handle"], e["entry_id"], e["applicability"]] for e in retrieval["items"]],
        "excluded": [[e["entry_id"], e["reason"]] for e in retrieval["excluded"]],
    }


def run_strict(req_raw, snap_raw, retrieval, raw, policy, support, control):
    trace = {}
    catalog = json.loads(policy)["catalog"]

    def action():
        req = request(req_raw, snap_raw, request_id=json.loads(req_raw)["request_id"],
                      class_map=class_map_of(control["class_map"]),
                      kb=SimpleNamespace(manifest_sha256=control["manifest_sha256"],
                                         policy=control["approval_policy_ref"]))
        return validate(raw, req=req, retrieval=retrieval, catalog=catalog,
                        support=frozenset(tuple(r) for r in json.loads(support)), trace=trace)

    result, draft = observe(action)
    return {**result, "checks": trace or None, "draft_sha256": sha(encoded(draft)) if draft else None}


def _ports(root: Path):
    key = str(root)
    if key not in _PORTS:
        _PORTS[key] = load_ports({n: root / "bundles" / n for n in BUNDLES})
    return _PORTS[key]


def run_knowledge_session(control, folders):

    def action():
        kb = loader().load(str(folders[control["bundle"]]), control["expected_manifest_sha256"],
                               control["approval_policy_ref"], purpose=control["purpose"],
                               allow_synthetic=control["allow_synthetic"])
        return KnowledgeAdapter.from_validated(kb, expected_manifest_sha256=control["port_manifest_sha256"],
                                               policy=control["approval_policy_ref"], mode=control["mode"], loader=loader())

    result, port = observe(action)
    return {
        **result,
        "manifest_sha256": port.manifest_sha256 if port else None,
        "knowledge_version": port.knowledge_version if port else None,
        "entry_ids": sorted(r["payload"]["entry_id"] for r in json.loads(port.entries_json)) if port else None,
    }


def _run_pipeline(case, root, *, observe_artifacts=None):
    root = Path(root)
    inputs = case["inputs"]
    read = lambda key: (root / inputs[key]).read_bytes()
    layer = case["layer"]
    if layer == "stub_set":
        control = json.loads(read("controls"))
        files = {k: (root / p).read_bytes() for k, p in control["artifact_files"].items()}
        result, _ = observe(lambda: stub.check_stub_set(read("stub_set"), files=files, app=control["app"]))
        return result
    if layer == "stub_selector":
        listing = v01._plain(v02.read_json(read("stub_set")))
        return {"diagnostic": None, **stub.select_case(listing, v01._plain(v02.read_json(read("request"))))}
    if layer == "knowledge_session":
        control = json.loads(read("controls"))
        return run_knowledge_session(control, {control["bundle"]: root / "bundles" / control["bundle"]})
    if layer == "knowledge_retrieval":
        control, query = json.loads(read("controls")), json.loads(read("query"))
        port = _ports(root)[control["bundle"]][1]
        result, retrieval = observe(lambda: port.retrieve(
            request_id=query["request_id"], category_ids=set(query["category_ids"]),
            context=query["context"], query=query["question"]))
        return {**result, **retrieval_summary(retrieval)}
    if layer == "strict_core":
        return run_strict(read("request"), read("snapshot"), json.loads(read("retrieval")), read("raw"),
                          read("policy"), read("support"), json.loads(read("controls")))
    if layer in ("app_pipeline", "full_pipeline", "runtime"):
        control = json.loads(read("controls"))
        port = _ports(root)[control["bundle"]][1]
        rows = [tuple(r) for r in json.loads(read("support"))]
        with tempfile.TemporaryDirectory() as tmp:
            if layer == "app_pipeline":
                listing = stub.check_stub_set(
                    read("stub_set"),
                    files={k: (root / p).read_bytes() for k, p in control["artifact_files"].items()},
                    app=control["app"])
                chosen = stub.select_case(listing, v01._plain(v02.read_json(read("request"))))
                case_doc = next(c for c in listing["cases"] if c["case_id"] == chosen["case_id"])
                ref = case_doc["raw_output"]
                raw = (root / control["artifact_files"][ref["path"]]).read_bytes() if ref else None
                capture = stub.RetrievalCapture(port)
                record, folder = run_analyze(
                    request_raw=read("request"), snapshot_raw=read("snapshot"), port=capture,
                    policy=read("policy"), support_rows=rows,
                    generator=stub.generator(case_doc, raw, capture), counter=stub.counter(case_doc),
                    journal_root=Path(tmp))
                if observe_artifacts is not None:
                    observe_artifacts(record, folder)
                return {"case_id": chosen["case_id"], **pipeline_result(record, folder)}
            generate, counter, cancel = scenario_hooks(control.get("scenario", {}), read("raw"))
            record, folder = run_analyze(
                request_raw=read("request"), snapshot_raw=read("snapshot"), port=port,
                policy=read("policy"), support_rows=rows, generator=generate, counter=counter,
                cancelled=cancel, journal_root=Path(tmp))
            if observe_artifacts is not None:
                observe_artifacts(record, folder)
            return pipeline_result(record, folder)
    if layer == "snapshot_c":
        control = json.loads(read("controls"))
        result, raw = observe(lambda: v02.derive_snapshot(
            read("event"), class_map=class_map_of(control["class_map"]),
            class_map_version=control["class_map_version"]))
        return {**result, "snapshot_sha256": sha(raw) if raw is not None else None}
    if layer == "admission_c":
        control = json.loads(read("controls"))
        artifacts = {k: (root / p).read_bytes() for k, p in control["artifact_files"].items()}
        result, out = observe(lambda: v04.admit(
            read("call"), artifacts=artifacts, trusted_pins=control["trusted_pins"],
            class_map=class_map_of(control["class_map"]),
            used_request_ids=frozenset(control["used_request_ids"])))
        listing = v01._plain(v02.read_json((root / control["stub_set"]).read_bytes()))
        chosen = stub.select_case(listing, v01._plain(v02.read_json(artifacts["request"])))
        call = v01._plain(v02.read_json(read("call")))
        return {**result, "snapshot_sha256": out["snapshot_sha256"] if out else None,
                "case_id": chosen["case_id"] if chosen["case_id"] == call["fixture_pin"]["case_id"] else None}
    if layer == "fallback_template":
        control = json.loads(read("controls"))
        tpl = stub.template_bytes(json.loads(read("policy"))["catalog"], control["n"], control["missing"])
        strict = run_strict(read("request"), read("snapshot"), json.loads(read("retrieval")), tpl,
                            read("policy"), read("support"), control)
        return {"template_sha256": sha(tpl), **{k: strict[k] for k in ("valid", "primary_code", "stage",
                                                                       "draft_sha256")}}
    if layer == "local_record":
        control = json.loads(read("controls"))
        artifacts = {k: (root / p).read_bytes() for k, p in control["artifact_files"].items()}
        result, _ = observe(lambda: v04.validate_local_record(read("record"), artifacts=artifacts))
        return result
    raise ValueError("unknown layer")


def run_case(case, root):
    """Observe inputs only; no expected artifact or manifest expected field is read."""
    root = Path(root).resolve()
    inputs, layer = case["inputs"], case["layer"]
    if layer.startswith("core_"):
        import sys
        return new_cases.run_case(case, root, sys.modules[__name__])
    read = lambda key: (root / inputs[key]).read_bytes()
    if layer == "blocked_record":
        ctl = json.loads(read("controls"))
        record, artifacts = v04.build_blocked_record(
            validator_contract_ref=profile()["validator_contract_ref"],
            request_artifact_id=ctl["request_artifact_id"], snapshot_artifact_id=ctl["snapshot_artifact_id"],
            c_state=json.loads(read("c_state")), stored_event=read("stored_event"),
            trusted_pins=ctl["trusted_pins"], class_map=p1.class_map_of(ctl["class_map"]),
            call_raw=read("call") if "call" in inputs else None,
            artifacts=p1._artifacts(root, ctl), used_request_ids=frozenset(ctl.get("used_request_ids", ())))
        if record is None:
            return {"created": False, "primary_code": artifacts["code"], "stage": artifacts["stage"],
                    "projection_sha256": None, "record_check": None}
        doc = json.loads(record)
        error = doc["admission_error"]
        del error["reason"]
        check, _ = p1.observe(lambda: v04.validate_local_record(record, artifacts=artifacts))
        return {"created": True, "primary_code": error["code"], "stage": error["stage"],
                "projection_sha256": sha(v02.canonical_bytes(doc)), "record_check": check}
    if layer == "stub_set":
        ctl = json.loads(read("controls"))
        result, _ = p1.observe(lambda: stub.check_stub_set(read("stub_set"),
            files=p1._artifacts(root, ctl), app=ctl["app"]))
        return result
    if layer == "integer_boundary":
        dval = importlib.import_module(loader().module.__package__ + ".knowledge_v1_r2_validation")
        KnowledgeV1Error, canonical = dval.KnowledgeV1Error, dval.canonical
        result = p1.run_case(case, root)
        try:
            raw = canonical(json.loads(read("raw")))
            block = {"valid": True, "primary_code": None, "stage": None, "canonical_sha256": sha(raw)}
        except KnowledgeV1Error as exc:
            block = {"valid": False, "primary_code": exc.code, "stage": "knowledge", "canonical_sha256": None}
        return dict(result, d_namespace=block)
    if layer == "admission":
        ctl = json.loads(read("controls"))
        result, out = observe(lambda: v04.admit(read("call"), artifacts=p1._artifacts(root, ctl),
            trusted_pins=ctl["trusted_pins"], class_map=class_map_of(ctl["class_map"]),
            used_request_ids=frozenset(ctl["used_request_ids"])))
        return {**result, **{k: out[k] if out else None for k in
                            ("snapshot_sha256", "event_body_bytes_sha256", "request_sha256")}}
    if layer == "local_record":
        ctl = json.loads(read("controls"))
        result, _ = observe(lambda: v04.validate_local_record(read("record"),
            artifacts=p1._artifacts(root, ctl), sealed_raw=read("sealed") if "sealed" in inputs else None))
        return result
    if layer in p1.LAYERS:
        return p1.run_case(case, root)
    if layer in ("snapshot_stored", "admission_stored"):
        case = dict(case, layer={"snapshot_stored": "snapshot_c", "admission_stored": "admission_c"}[layer])
    return _run_pipeline(case, root)


HASH_FIELDS = frozenset({"retrieval_sha256", "retrieval_result_sha256", "draft_sha256",
                         "attempt_projection_sha256", "validation_projection_sha256",
                         "projection_sha256"})


class MigrationBoundaryError(RuntimeError):
    """An inherited observation crossed the approved change set: stop publication."""


def allowed_case(case):
    layer = case["layer"]
    return (layer in {"knowledge_retrieval", "app_pipeline", "full_pipeline", "runtime", "fallback_template"}
            or layer == "blocked_record" and case["expected"]["created"]
            or layer == "strict_core" and case["expected"]["valid"])


def package_files(root):
    root = Path(root)
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and p != root / "manifest.json"}


def retrieval_migration_seeds(cases, original):
    """Bind hashes even when a pipeline's retrieval bytes were not shipped separately.

    Reversing only the approved scope identity must reproduce the prior recorded
    retrieval hash. A content/selection change fails this check before migration.
    """
    seeds, artifact_targets = {}, {}
    for case in cases:
        if case["layer"] not in ("app_pipeline", "full_pipeline", "runtime"):
            continue
        inputs = case["inputs"]
        captured = {}
        def capture(record, folder, captured=captured):
            captured.update({p.name: p.read_bytes() for p in folder.iterdir()})
            captured["draft"] = encoded(record["draft"]) if record["draft"] is not None else None
        _run_pipeline(case, PRIOR, observe_artifacts=capture)
        current = json.loads(captured["RETRIEVAL.json"])
        previous = json.loads(encoded(current))
        previous["retrieval_config"]["scope_authority"] = "D_adea206_Selection"
        previous["retrieval_config_sha256"] = sha(encoded(previous["retrieval_config"]))
        old_raw, new_raw = encoded(previous), encoded(current)
        if sha(old_raw) != case["expected"]["retrieval_result_sha256"]:
            raise MigrationBoundaryError("retrieval changed beyond scope identity: " + case["case_id"])
        seeds[sha(old_raw)] = (sha(new_raw), len(new_raw) - len(old_raw))
        if "attempt_expected" in inputs:
            path = inputs["attempt_expected"]
            old_attempt = json.loads(original[path])
            if old_attempt["validation_sha256"] is not None:
                # Some pipelines ship ATTEMPT but no standalone VALIDATION. Bind
                # its actual successor hash, not only the comparison projection.
                seeds[old_attempt["validation_sha256"]] = (sha(captured["VALIDATION.json"]), 0)
            artifact_targets[path] = captured["ATTEMPT.json"]
        if "draft_expected" in inputs:
            artifact_targets[inputs["draft_expected"]] = captured["draft"]
    return seeds, artifact_targets


def migrate_blobs(original, cases):
    """Preserve raw lexical forms and deliberate defects; propagate only pinned identities.

    Artifact references form a DAG. Recompute from original bytes each round so that
    an intentionally off-by-one size remains off-by-one after its target grows.
    Content filenames remain historical opaque IDs, not assertions of current hashes.
    """
    pin = profile()
    literals = {b'"nova508.llm.analysis-local-record.v0.2"': encoded(v04.RECORD_VERSION),
                b'"D_adea206_Selection"': encoded(loader().scope_authority),
                b'"L:b23d8dc"': encoded(pin["validator_contract_ref"])}
    seeds = {"167d2bc1262ab68d1a78478d1ed7d2dd6f4a7d6e7019478c70c231e7f8d02aee":
             (pin["validator_sha256"], 0)}
    retrieval_seeds, artifact_targets = retrieval_migration_seeds(cases, original)
    seeds.update(retrieval_seeds)

    def configs(value):
        if isinstance(value, dict):
            if value.get("scope_authority") == "D_adea206_Selection":
                newer = dict(value, scope_authority=loader().scope_authority)
                seeds[sha(encoded(value))] = (sha(encoded(newer)), len(encoded(newer)) - len(encoded(value)))
            for child in value.values():
                configs(child)
        elif isinstance(value, list):
            for child in value:
                configs(child)
    for raw in original.values():
        try:
            configs(json.loads(raw))
        except (ValueError, UnicodeError, RecursionError):
            pass
    hashes = dict(seeds)
    token = re.compile(rb'"([0-9a-f]{64})"')
    ref = re.compile(rb'"sha256":"([0-9a-f]{64})","size_bytes":([0-9]+)')

    def convert(raw):
        for old, new in literals.items():
            raw = raw.replace(old, new)
        def resize(match):
            digest = match[1].decode()
            delta = hashes.get(digest, (None, 0))[1]
            return b'"sha256":"' + match[1] + b'","size_bytes":' + str(int(match[2]) + delta).encode()
        raw = ref.sub(resize, raw)
        return token.sub(lambda m: encoded(hashes[m[1].decode()][0]) if m[1].decode() in hashes else m[0], raw)

    for _ in range(20):
        result = {p: convert(raw) for p, raw in original.items()}
        newer = dict(seeds)
        for path, raw in original.items():
            changed = result[path]
            if changed != raw:
                entry = (sha(changed), len(changed) - len(raw))
                old = sha(raw)
                if old in newer and newer[old] != entry:
                    raise ValueError("inconsistent artifact migration")
                newer[old] = entry
        if hashes == newer:
            if any(result[p] != raw for p, raw in artifact_targets.items()):
                raise MigrationBoundaryError("pipeline artifact changed beyond pinned hash propagation")
            return result
        hashes = newer
    raise ValueError("artifact reference migration did not converge")


def check_app(original, migrated):
    paths = {p for p in original if p.startswith("app_e01/")}
    if len(paths) != 31 or paths != {p for p in migrated if p.startswith("app_e01/")}:
        raise MigrationBoundaryError("app asset set changed")
    changed = [p for p in paths if original[p] != migrated[p]]
    if changed != ["app_e01/app_constants.json"]:
        raise MigrationBoundaryError("app assets outside approved constants changed")
    before, after = (json.loads(group[changed[0]]) for group in (original, migrated))
    before["pins"]["retrieval_pin"]["config_sha256"] = after["pins"]["retrieval_pin"]["config_sha256"]
    if before != after:
        raise MigrationBoundaryError("app constants changed outside retrieval config hash")


def write_blobs(destination, blobs):
    if len({path.casefold() for path in blobs}) != len(blobs):
        raise ValueError("case-insensitive fixture path collision")
    destination.mkdir(parents=True, exist_ok=False)
    for path, raw in blobs.items():
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def carry_cases():
    verify_core_pin()
    raw = (PRIOR / "manifest.json").read_bytes()
    if sha(raw) != PRIOR_SHA:
        raise ValueError("prior package manifest changed")
    manifest = json.loads(raw)
    original = package_files(PRIOR)
    for path, ref in manifest["files"].items():
        if sha(original[path]) != ref["sha256"] or len(original[path]) != ref["size_bytes"]:
            raise ValueError("prior package file changed: " + path)
    if len(manifest["cases"]) != 563 or sum(map(allowed_case, manifest["cases"])) != 178:
        raise MigrationBoundaryError("inherited change set differs")
    migrated = migrate_blobs(original, manifest["cases"])
    check_app(original, migrated)
    changes, violations = [], []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "package"
        write_blobs(work, migrated)
        for case in manifest["cases"]:
            try:
                actual = run_case(case, work)
            except Exception as exc:  # noqa: BLE001 — stop on any unapproved observation
                violations.append({"case_id": case["case_id"], "exception": type(exc).__name__, "detail": str(exc)})
                continue
            prior = case["expected"]
            fields = {k for k in set(prior) | set(actual) if prior.get(k) != actual.get(k)}
            if fields and (not allowed_case(case) or not fields <= HASH_FIELDS or set(prior) != set(actual)):
                violations.append({"case_id": case["case_id"], "fields": sorted(fields), "before": prior, "actual": actual})
                continue
            if fields:
                changes.append({"case_id": case["case_id"], "layer": case["layer"], "fields": sorted(fields)})
            case["expected"] = actual
            case["expected_source"] = "manual_literal+L_" + profile()["core_commit"][:7] + "_core+D_" + loader().pin["oracle_commit"][:7] + "_loader"
    if violations:
        raise MigrationBoundaryError(json.dumps(violations, ensure_ascii=True))
    return manifest, migrated, changes


SOURCES = ("llm/s1_phone_goldens_p2d.py", "llm/s1_phone_expect_p2d.py", "llm/s1_phone_cases_p2d.py",
           "llm/contracts/s1_v02/golden_manifest.v0.4.schema.json", PROFILE_PATH)


def add_new_cases(manifest, blobs):
    def put(path, raw):
        if path in blobs and blobs[path] != raw:
            raise ValueError("new fixture collision")
        blobs[path] = raw
        return path
    base_case = next(c for c in manifest["cases"] if c["case_id"] == "R2_failed_strict_json")
    base_ctl = json.loads(blobs[base_case["inputs"]["controls"]])
    base = {"artifact_files": base_ctl["artifact_files"], "record_template": base_case["inputs"]["record"]}
    admission = next(c for c in manifest["cases"] if c["layer"] == "admission_stored" and c["expected"]["valid"])
    normal = hand.normal_raw(json.loads(blobs["app_e01/policy.json"])["catalog"])
    d_manifest_raw = git_bytes(D_ROOT + "manifest.json")
    if sha(d_manifest_raw) != "9c2d7a0f8846365655b1d2036861ed71cec354389ee39d029c7075038e46e9eb":
        raise ValueError("D catalog manifest mismatch")
    d_manifest = json.loads(d_manifest_raw)
    for spec in hand.recipes():
        cid, layer = spec["case_id"], spec["layer"]
        control = dict(base, **spec["control"])
        raw = spec["raw"]
        if control.get("raw_kind"):
            raw = normal
            if control["raw_kind"] == "surrogate_text":
                value = json.loads(normal)
                value["statements"][0]["text"] = "\ud800"
                raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        operation = control.get("operation")
        if operation == "old_retrieval_pin":
            control.update(admission_controls=admission["inputs"]["controls"], admission_call=admission["inputs"]["call"])
        if operation in ("bundle_depth", "bundle_time"):
            d_id = {"bundle_depth": "BUNDLE2-depth65", "bundle_time": "TIME-any-separator"}[operation]
            d_case = next(c for c in d_manifest["cases"] if c["case_id"] == d_id)
            bundle = dict(d_case["inputs"]["bundle"])
            for ref in bundle["files"].values():
                data = git_bytes(D_ROOT + ref["path"])
                if sha(data) != ref["sha256"] or len(data) != ref["size_bytes"]:
                    raise ValueError("D case input mismatch")
                put("d_source/" + ref["path"], data)
            expected_raw = git_bytes(D_ROOT + d_case["expected"]["path"])
            if sha(expected_raw) != d_case["expected"]["sha256"]:
                raise ValueError("D published expectation mismatch")
            published = json.loads(expected_raw)
            if published != {"valid": spec["expected"]["valid"], "error_code": spec["expected"]["primary_code"]}:
                raise ValueError("hand code differs from D published expectation")
            put("d_source/" + d_case["expected"]["path"], expected_raw)
            put("d_source/" + d_id + ".provenance.json", encoded({"release": profile()["loader"]["release_commit"],
                "source_manifest_sha256": sha(d_manifest_raw), "case": d_case}))
            control["d_bundle"] = dict(bundle, bundle_dir="d_source/" + bundle["bundle_dir"])
        inputs = {"raw": put("new/" + cid + "/raw.bin", raw)}
        if layer != "core_parse":
            inputs["controls"] = put("new/" + cid + "/controls.json",
                json.dumps(control, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())
        expected = spec["expected"]
        manifest["layers"][layer] = {"execute": "[합성] r2 고정 경로; 손 기대와 입력 관측 분리",
            "inputs_required": sorted(inputs), "inputs_optional": [], "expected_fields": sorted(expected),
            "compare": "지정 필드 전체 동등; 예상값을 실행 함수에 전달하지 않음"}
        manifest["cases"].append({"case_id": cid, "layer": layer, "inputs": inputs, "expected": expected,
            "profile": "e01_phone_demo", "guards": {}, "mutation_of": None,
            "expected_source": "D_8a5b38e_loader" if operation in ("bundle_depth", "bundle_time") else "manual_literal"})
    return manifest, blobs


def build_phase2_v04(destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("refusing to overwrite a dataset")
    manifest, blobs, changes = carry_cases()
    manifest, blobs = add_new_cases(manifest, blobs)
    pin = profile()
    blobs["pins/core_profile_pin.json"] = (ROOT / PROFILE_PATH).read_bytes()
    for name in ("loader_profile_pin.json", "release_pins.json", "catalog_pin.json"):
        blobs["pins/" + name] = git_bytes(D_ROOT + name)
    blobs["pins/expected_changes.json"] = encoded(changes)
    manifest["dataset_version"] = DATASET
    manifest["oracles"]["L_commit"] = pin["core_commit"]
    manifest["oracles"]["D_commit"] = loader().pin["oracle_commit"]
    sources = manifest["oracles"]["source_files"]
    # Keep historical producers explicit; do not label their pins as current D sources.
    for path in list(sources):
        if path.startswith("D/"):
            sources["D_adea206/" + path[2:]] = sources.pop(path)
    sources.update({path: ref["sha256"] for path, ref in pin["source_files"].items()})
    sources.update({path: sha((ROOT / path).read_bytes()) for path in SOURCES})
    sources.update({"D_a417f47/" + path: ref["sha256"] for path, ref in loader().pin["source_files"].items()})
    manifest["layers"]["local_record"]["execute"] = "로컬 레코드 v0.3 검사; v0.2와 같은 검사 순서, 새 형제 schema"
    manifest["layers"]["blocked_record"]["execute"] += "; 레코드 v0.3와 검증기 profile r2"
    manifest["files"] = {p: {"sha256": sha(raw), "size_bytes": len(raw)} for p, raw in sorted(blobs.items())}
    manifest_raw = encoded(manifest)
    v04.validate_manifest(manifest_raw, files=blobs)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "candidate"
        write_blobs(work, blobs)
        differences = []
        for case in manifest["cases"][563:]:
            try:
                actual = run_case(case, work)
            except Exception as exc:  # noqa: BLE001 — report new-case harness defects
                actual = {"exception": type(exc).__name__, "detail": str(exc)}
            if actual != case["expected"]:
                differences.append({"case_id": case["case_id"], "expected": case["expected"], "actual": actual})
        if differences:
            raise ValueError(json.dumps(differences, ensure_ascii=True))
    write_blobs(destination, blobs)
    (destination / "manifest.json").write_bytes(manifest_raw)
    return manifest


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--d-snapshot", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        configure(args.d_snapshot or materialize_loader(Path(tmp) / "loader"))
        manifest = build_phase2_v04(args.output)
    print(json.dumps({"dataset": DATASET, "cases": len(manifest["cases"]), "files": len(manifest["files"])}))


if __name__ == "__main__":
    main()

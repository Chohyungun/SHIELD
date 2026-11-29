"""Offline producer of package s1-phone-phase2-v0.2 (검증 규칙 §2: grounded app cases).

Adds grounded stub cases to the L app stub list: selected when the request `context` object equals
a D e01-phone preset (request form), sealed with the retrieval expectation (handle -> entry_id,
entry_sha256, applicability), re-checked by the stub at generation. Package s1-phone-phase2-v0.1
stays as sealed; its producer and stub module are reused unchanged. Expectations: hand literals
from llm.s1_phone_expect_p2b, canonical results from core b23d8dc analyze on the D-loaded port.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

from llm import s1_phone_contract as v01
from llm import s1_phone_contract_v02 as v02
from llm import s1_phone_expect_p2 as hand
from llm import s1_phone_expect_p2b as handb
from llm import s1_phone_goldens_p2 as p2
from llm import s1_phone_stub as stub
from llm.knowledge_adapter import StrictFailure, encoded, sha

ROOT = p2.ROOT
DATASET = "s1-phone-phase2-v0.2"
SOURCES = (*p2.SOURCES, "llm/s1_phone_expect_p2b.py", "llm/s1_phone_goldens_p2b.py")
LAYERS = {k: p2.LAYERS[k] for k in ("stub_set", "stub_selector", "app_pipeline", "local_record")}
LAYERS["stub_set"] = dict(
    LAYERS["stub_set"],
    execute=LAYERS["stub_set"]["execute"]
    + ". 근거 사례: preset context sha · 6키 · 유일성, 사례 context_missing = preset 판정, 키 겹침 금지",
)
LAYERS["app_pipeline"] = dict(
    LAYERS["app_pipeline"],
    execute=LAYERS["app_pipeline"]["execute"]
    + ". 근거 사례는 생성 단계에서 실제 조회 결과(handle · entry_id · entry_sha256 · applicability)가 "
    "봉인 기대와 같을 때만 봉인 raw, 다르면 INPUT_INVALID/generation",
)
GROUNDED_KINDS = ("definition", "observation", "check")


def grounded_rows(catalog, retrieval, ledger_rows, n):
    """Base 4 statements plus, per retrieval item in handle order: a grounded statement for a
    matched definition/observation/check with a ledger row, or a scope question for an unknown
    item. Domain items link every detection handle; common items link none. No cause statement."""
    handles = [f"d{i}" for i in range(n)]
    texts = {(r[1], r[3], r[4]): r[0] for r in ledger_rows}
    extra = []
    for item in retrieval["items"]:
        d = handles if item["area"] == "domain" else []
        if item["applicability"] == "unknown":
            extra.append(p2.statement(catalog, "scope_question", d=d, e=[item["handle"]]))
            continue
        if item["kind"] not in GROUNDED_KINDS:
            continue
        key = p2.GROUNDED_KEYS[item["kind"]]
        c = next(x for x in catalog if x["key"] == key)
        if texts.get((item["entry_id"], c["section"], c["assertion"])) == sha(c["text"].encode()):
            extra.append(p2.statement(catalog, key, d=d, e=[item["handle"]]))
    return extra


def build_phase2_v02(destination: Path, *, d_snapshot: Path) -> dict:
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("refusing to overwrite an existing dataset")
    d_hashes = p2.check_d_snapshot(d_snapshot)
    for name in ("llm/statement_validation.py", "llm/knowledge_adapter.py", "llm/statement_adapter.py"):
        if (ROOT / name).read_bytes() != p2.git_show(p2.L_COMMIT, name):
            raise ValueError("accepted L source changed: " + name)
    bundles = p2.d_bundle_bytes()
    blobs, cases = {}, []

    def put(path, raw):
        if path in blobs and blobs[path] != raw:
            raise ValueError("fixture path collision: " + path)
        blobs[path] = raw
        return path

    def add(cid, layer, inputs, expected, source, parent=None):
        cases.append({"case_id": cid, "layer": layer, "profile": "e01_phone_demo", "inputs": inputs,
                      "guards": {}, "mutation_of": parent, "expected_source": source,
                      "expected": expected})

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        folders = {}
        for name, files in bundles.items():
            folders[name] = tmp / "bundles" / name
            folders[name].mkdir(parents=True)
            for f, raw in files.items():
                (folders[name] / f).write_bytes(raw)
                put(f"bundles/{name}/{f}", raw)
        ports = p2.load_ports(folders)
        configs = p2.config_bytes(ports)
        for path, raw in configs.items():
            if (ROOT / path).read_bytes() != raw:
                raise ValueError("config bytes differ from the recomputed value: " + path)
        policy = configs[p2.POLICY_PATH]
        catalog = json.loads(policy)["catalog"]
        ledger = configs[p2.LEDGER_PATHS["e01"]]
        rows = [tuple(r) for r in json.loads(ledger)]
        policy_file = put("app_e01/policy.json", policy)
        support_file = put("app_e01/support_e01.json", ledger)
        port = ports["e01"][1]
        policy_sha = sha(policy)

        # ------------------------------------------------ final L app stub list
        raws = {}
        stub_cases = []

        def seal(raw):
            path = f"raw/{sha(raw)}.bin"
            put("app_e01/" + path, raw)
            return {"path": path, "sha256": sha(raw), "size_bytes": len(raw)}

        for cid, low, high, hold, missing, behavior in hand.stub_grid():
            raw_ref = None
            if behavior == "sealed_raw":
                raws[cid] = hand.template(low, missing)
                raw_ref = seal(raws[cid])
            stub_cases.append({
                "case_id": cid,
                "guards": {"profile": hand.PROFILE, "class_map_pin": hand.E01_MAP_PIN,
                           "detection_count_min": low, "detection_count_max": high,
                           "hold_flag": hold, "context_missing": missing, "context_sha256": None},
                "behavior": behavior, "raw_output": raw_ref, "finish_reason": "stop",
                "synthetic_counts": {"input": 10, "output": 10}, "retrieval_expectation": None,
            })
        presets = []
        for preset, preset_id in handb.PRESET_IDS.items():
            context = p2.request_context(p2.PRESETS[preset])
            presets.append({
                "preset_id": preset_id,
                "source": "지식 모듈 e473163 e01-phone 질의 context " + preset_id + "-* (request 형식)"
                if preset != "full_depth"
                else "E01-full + depth_observation (L 변형, D 조회는 이 키를 쓰지 않음)",
                "request_context": context,
                "context_sha256": stub.context_sha256(context),
            })
        expectations = {}
        for cid, n, hold, preset in handb.grounded_grid():
            context = p2.request_context(p2.PRESETS[preset])
            values = {k: v["value"] for k, v in context.items() if v["value"] is not None}
            retrieval = port.retrieve(request_id=p2.REQ_PREFIX + "000000000000",
                                      category_ids={302} if n else set(), context=values,
                                      query=hand.QUESTION)
            missing = stub.context_missing(context)
            body = p2.base_rows(catalog, n, missing)
            raw = encoded({"statements": [body[0], *grounded_rows(catalog, retrieval, rows, n), *body[1:]]})
            raws[cid] = raw
            expectations[cid] = stub.retrieval_rows(retrieval)
            stub_cases.append({
                "case_id": cid,
                "guards": {"profile": hand.PROFILE, "class_map_pin": hand.E01_MAP_PIN,
                           "detection_count_min": n, "detection_count_max": n, "hold_flag": hold,
                           "context_missing": missing,
                           "context_sha256": stub.context_sha256(context)},
                "behavior": "sealed_raw", "raw_output": seal(raw), "finish_reason": "stop",
                "synthetic_counts": {"input": 10, "output": 10},
                "retrieval_expectation": expectations[cid],
            })
        stub_doc = {"schema_version": stub.STUB_SET_VERSION, "synthetic": True, "profile": hand.PROFILE,
                    "class_map_pin": hand.E01_MAP_PIN, "question": hand.QUESTION,
                    "context_presets": presets, "cases": stub_cases}
        stub_raw = v01.canonical_bytes(stub_doc)
        stub_file = put("app_e01/stub_set.json", stub_raw)
        raw_files = {f"raw/{sha(r)}.bin": f"app_e01/raw/{sha(r)}.bin" for r in raws.values()}
        app = {"stub_set_sha256": sha(stub_raw), "profile": hand.PROFILE, "class_map_pin": hand.E01_MAP_PIN}
        probe = port.retrieve(request_id=p2.REQ_PREFIX + "000000000000", category_ids={302}, context={},
                              query=hand.QUESTION)
        pins = {
            "bundle_pin": {"manifest_sha256": hand.E01_MANIFEST, "approval_policy_ref": hand.APPROVAL,
                           "purpose": "phone_distribution", "allow_synthetic": True},
            "class_map_pin": hand.E01_MAP_PIN,
            "generation_pin": {"schema": "nova508.llm.statement-s1.v1", "policy_sha256": policy_sha,
                               "support_ledger_sha256": sha(ledger)},
            "retrieval_pin": {"schema": "nova508.llm.synthetic-retrieval.v2",
                              "config_sha256": probe["retrieval_config_sha256"],
                              "common_concepts": ["GEN"]},
            "fixture_pin": {"manifest_sha256": sha(stub_raw), "case_id": None},
        }
        put("app_e01/app_constants.json", hand.dumps({**app, "pins": pins, "question": hand.QUESTION}))

        # ------------------------------------------------ stub_set (grounded rules)
        def variant(label):
            doc = copy.deepcopy(stub_doc)
            by_id = {c["case_id"]: c for c in doc["cases"]}
            target = by_id[handb.grounded_id(1, False, "full")]
            if label == "preset_hash_mismatch":
                doc["context_presets"][0]["context_sha256"] = "0" * 64
            if label == "duplicate_preset_context":
                doc["context_presets"][1]["request_context"] = doc["context_presets"][0]["request_context"]
                doc["context_presets"][1]["context_sha256"] = doc["context_presets"][0]["context_sha256"]
            if label == "preset_missing_key":
                doc["context_presets"][0]["request_context"].pop("depth_observation")
            if label == "grounded_without_preset":
                target["guards"]["context_sha256"] = "0" * 64
            if label == "grounded_missing_flag":
                target["guards"]["context_missing"] = False
            if label == "grounded_overlap":
                target["guards"]["detection_count_max"] = 2
            if label == "grounded_no_expectation":
                target["retrieval_expectation"] = None
            if label == "grounded_precondition":
                target.update(behavior="precondition_failed", raw_output=None, retrieval_expectation=None)
            if label == "profile_consistent":
                doc["profile"] = "e01_phone_other"
                for c in doc["cases"]:
                    c["guards"]["profile"] = "e01_phone_other"
            if label == "map_pin_consistent":
                doc["class_map_pin"] = dict(doc["class_map_pin"], file_sha256="0" * 64)
                for c in doc["cases"]:
                    c["guards"]["class_map_pin"] = doc["class_map_pin"]
            if label == "preset_hash_consistent":
                old = doc["context_presets"][0]["context_sha256"]
                doc["context_presets"][0]["context_sha256"] = "0" * 64
                for c in doc["cases"]:
                    if c["guards"]["context_sha256"] == old:
                        c["guards"]["context_sha256"] = "0" * 64
            if label == "empty_interval":
                doc["cases"].append({
                    "case_id": "E01_STUB_empty_h0_cm",
                    "guards": dict(by_id[hand.case_id(1, False, True)]["guards"], detection_count_min=1,
                                   detection_count_max=0),
                    "behavior": "precondition_failed", "raw_output": None, "finish_reason": "stop",
                    "synthetic_counts": {"input": 10, "output": 10}, "retrieval_expectation": None,
                })
            raw = v01.canonical_bytes(doc)
            return raw, dict(app, stub_set_sha256=sha(raw))

        for cid, result in handb.STUB_SET.items():
            raw, app_c = variant(cid.split("_", 1)[1])
            add(cid, "stub_set",
                {"stub_set": put(f"stub_set/{cid}.json", raw),
                 "controls": put(f"stub_set/{cid}.controls.json",
                                 hand.dumps({"app": app_c, "artifact_files": raw_files}))},
                {"valid": result is None, "primary_code": result[0] if result else None,
                 "stage": result[1] if result else None}, "manual_literal", None if cid == "SSG_ok" else "SSG_ok")

        # ------------------------------------------------ requests
        def preset_request(n, hold, context, rid):
            snap = hand.grid_snapshot(n, hold)
            doc = p2.request_doc(snap, context, request_id=rid, bundle="e01", policy_sha=policy_sha)
            return v01.canonical_bytes(doc), snap

        # ------------------------------------------------ stub_selector
        for (n, hold, preset), expected_id in handb.selector_expectations().items():
            cid = f"SELG_n{n}_h{int(hold)}_{preset}"
            req, _ = preset_request(n, hold, p2.request_context(p2.PRESETS[preset]), hand.p1.REQUEST_ID)
            add(cid, "stub_selector",
                {"stub_set": stub_file, "request": put(f"stub_selector/{cid}.request.json", req)},
                {"case_id": expected_id, "diagnostic": None}, "manual_literal")
        for cid, (preset, key, value, expected_id) in handb.NEAR_MISS.items():
            context = p2.request_context(dict(p2.PRESETS[preset], **{key: value}))
            req, _ = preset_request(1, False, context, hand.p1.REQUEST_ID)
            add(cid, "stub_selector",
                {"stub_set": stub_file, "request": put(f"stub_selector/{cid}.request.json", req)},
                {"case_id": expected_id, "diagnostic": None}, "manual_literal")

        # ------------------------------------------------ app_pipeline (final list)
        index = 1000
        runs = {}

        def pipeline(cid, n, hold, context, expected_id, listing_raw, listing, app_c, parent=None):
            nonlocal index
            index += 1
            rid = p2.REQ_PREFIX + f"{index:012d}"
            req, snap = preset_request(n, hold, context, rid)
            case = next(c for c in listing["cases"] if c["case_id"] == expected_id)
            raw = raws.get(expected_id) if case["behavior"] == "sealed_raw" else None
            fail_recheck = cid in handb.RECHECK

            def closure(_prompt):
                # Hand decision (handb.RECHECK, base precondition cases): which runs must fail.
                if raw is None or fail_recheck:
                    raise StrictFailure("INPUT_INVALID", stub.PRECONDITION, stage="generation")
                return raw, "stop"

            counts = iter([case["synthetic_counts"]["input"], case["synthetic_counts"]["output"]])
            record, folder = p2.run_analyze(request_raw=req, snapshot_raw=snap, port=port, policy=policy,
                                            support_rows=rows, generator=closure,
                                            counter=lambda _t: next(counts),
                                            journal_root=tmp / "journal" / cid)
            runs[cid] = (record, folder, req, snap, expected_id, listing_raw)
            control = {"bundle": "e01", "artifact_files": raw_files, "app": app_c}
            list_file = stub_file if listing_raw == stub_raw else put(f"app/{cid}.stub_set.json", listing_raw)
            inputs = {
                "stub_set": list_file,
                "request": put(f"app/{cid}.request.json", req),
                "snapshot": put(f"app/{cid}.snapshot.json", snap),
                "policy": policy_file,
                "support": support_file,
                "controls": put("app/e01.controls.json" if listing_raw == stub_raw else f"app/{cid}.controls.json",
                                hand.dumps(control)),
                "attempt_expected": put(f"app/{cid}.ATTEMPT.json", (folder / "ATTEMPT.json").read_bytes()),
            }
            if record["draft"] is not None:
                inputs["draft_expected"] = put(f"app/{cid}.draft.json", encoded(record["draft"]))
            add(cid, "app_pipeline", inputs, {"case_id": expected_id, **p2.pipeline_result(record, folder)},
                "manual_literal+L_b23d8dc_analyze+D_adea206_loader", parent)

        for cid, n, hold, preset in handb.grounded_grid():
            expected_id = handb.selector_expectations()[(n, hold, preset)]
            pipeline("APPG_" + cid.split("E01_STUB_", 1)[1], n, hold, p2.request_context(p2.PRESETS[preset]),
                     expected_id, stub_raw, stub_doc, app)
        for _cid, low, _high, hold, missing, _behavior in hand.stub_grid():
            pipeline(f"APPB_n{low if low < 4 else '4plus'}_h{int(hold)}_c{'m' if missing else 'f'}", low, hold,
                     hand.BASE_MISSING if missing else hand.BASE_FULL,
                     hand.selector_expectations()[(low, hold, missing)], stub_raw, stub_doc, app)
        for cid in handb.RECHECK:
            doc = copy.deepcopy(stub_doc)
            target = next(c for c in doc["cases"] if c["case_id"] == handb.RECHECK_CASE)
            rows_e = target["retrieval_expectation"]
            if cid == "RCG_entry_sha_changed":
                rows_e[0]["entry_sha256"] = ("1" if rows_e[0]["entry_sha256"][0] == "0" else "0") + rows_e[0][
                    "entry_sha256"][1:]
            if cid == "RCG_applicability_changed":
                rows_e[-1]["applicability"] = "unknown" if rows_e[-1]["applicability"] == "matched" else "matched"
            if cid == "RCG_item_missing":
                rows_e.pop()
            if cid == "RCG_item_extra":
                rows_e.append(dict(rows_e[-1], handle=f"e{len(rows_e)}"))
            listing_raw = v01.canonical_bytes(doc)
            pipeline(cid, 1, False, p2.request_context(p2.PRESETS["full"]), handb.RECHECK_CASE, listing_raw, doc,
                     dict(app, stub_set_sha256=sha(listing_raw)), "APPG_n1_h0_g_full")
        for cid, counts in handb.COUNTS.items():
            doc = copy.deepcopy(stub_doc)
            next(c for c in doc["cases"] if c["case_id"] == handb.COUNTS_CASE)["synthetic_counts"] = counts
            listing_raw = v01.canonical_bytes(doc)
            pipeline(cid, 1, False, p2.request_context(p2.PRESETS["full"]), handb.COUNTS_CASE, listing_raw, doc,
                     dict(app, stub_set_sha256=sha(listing_raw)), "APPG_n1_h0_g_full")

        # ------------------------------------------------ local_record
        validator_sha = sha((ROOT / "llm/statement_validation.py").read_bytes())
        sources = {
            "R3_completed_grounded_full_n1": "APPG_n1_h0_g_full",
            "R3_completed_grounded_depth_n2": "APPG_n2_h0_g_full_depth",
            "R3_failed_recheck": "RCG_entry_sha_changed",
        }
        for cid, run_id in sources.items():
            record, folder, req, snap, case_id, listing_raw = runs[run_id]
            run_pins = copy.deepcopy(pins)
            run_pins["fixture_pin"]["manifest_sha256"] = sha(listing_raw)
            doc = json.loads(snap)
            rec, art = p2.attempt_record(record=record, folder=folder, req=req, snap=snap,
                                         event=hand.grid_event(len(doc["observations"]), doc["hold"]["flag"]),
                                         pins=run_pins, case_id=case_id, validator_sha=validator_sha)
            files = {k: put(f"artifacts/{sha(v)}.bin", v) for k, v in sorted(art.items())}
            result = handb.LOCAL_RECORD[cid]
            add(cid, "local_record",
                {"record": put(f"local_record/{cid}.json", rec),
                 "controls": put(f"local_record/{cid}.controls.json", hand.dumps({"artifact_files": files}))},
                {"valid": result is None, "primary_code": result[0] if result else None,
                 "stage": result[1] if result else None}, "manual_literal")

    manifest = {
        "schema_version": v02.MANIFEST_VERSION,
        "dataset_version": DATASET,
        "synthetic": True,
        "deployment": "test_resources_with_app_asset_subset",
        "reader": p2.READER,
        "oracles": {
            "L_commit": p2.L_COMMIT,
            "D_commit": p2.D_COMMIT,
            "source_files": {
                **{p: sha((ROOT / p).read_bytes()) for p in SOURCES},
                **d_hashes,
                **{f"D_{p2.D_BUNDLE_COMMIT}/{p2.D_BUNDLE_ROOT}/{p2.BUNDLES[n][0]}/{f}": sha(raw)
                   for n, files in bundles.items() for f, raw in files.items()},
            },
        },
        "profiles": {"e01_phone_demo": p2.PROFILES["e01_phone_demo"]},
        "layers": LAYERS,
        "files": {p: {"sha256": sha(raw), "size_bytes": len(raw)} for p, raw in sorted(blobs.items())},
        "cases": cases,
    }
    manifest_raw = hand.dumps(manifest)
    v02.validate_manifest(manifest_raw, files=blobs)
    destination.mkdir(parents=True, exist_ok=False)
    for path, raw in blobs.items():
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (destination / "manifest.json").write_bytes(manifest_raw)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--d-snapshot", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_phase2_v02(args.output, d_snapshot=args.d_snapshot)
    print(json.dumps({"dataset_version": DATASET, "cases": len(manifest["cases"]),
                      "manifest_sha256": sha((args.output / "manifest.json").read_bytes())}))


if __name__ == "__main__":
    sys.exit(main())

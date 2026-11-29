"""Deterministic review supplement, carrying 535 cases and adding hand counterexamples.

Existing packages and app assets remain pinned. Schema v0.3 only extends the dataset enum;
wire schema_version remains v0.2 as approved. No model, network or data downloads.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import tempfile
from pathlib import Path

from llm import s1_phone_contract as v01
from llm import s1_phone_contract_v02 as v02
from llm import s1_phone_contract_v03 as v03
from llm import s1_phone_expect_p2c as hand
from llm import s1_phone_goldens_p2 as p2
from llm import s1_phone_goldens_v02 as p1
from llm import s1_phone_stub_v03 as stub
from llm.knowledge_adapter import sha

ROOT = Path(__file__).resolve().parents[1]
DATASET = "s1-phone-phase2-v0.3"
OUTPUT = ROOT / "tests/llm/fixtures/s1_phone_p2_v03"
PRIOR = {
    "s1_phone_p1_v02": "7c4d18ac9fb8f6da09020a0dc088c56d8b5dd5bba9bc1f48e7e47abbbd029e21",
    "s1_phone_p2_v01": "381d6961c7587e4daa467d1e1935f41237977a84f7ba52db027a87d9a7fa92d3",
    "s1_phone_p2_v02": "fd10ebeadaa3d41633e5007727888e59926f1982c30757b092b891f2aa116633",
}
EVENT_COMMIT = "ba5ebec0aa3a1896087c21b65b3a2da887929db6"
EVENT_ROOT = "mobile/contracts/event_bodies_v02"
EVENT_MANIFEST_SHA = "1a8429249532c8af665db08135b46a7a062e2e85a3453190f3366225d9da7c01"
SOURCES = (
    "llm/s1_phone_contract_v03.py", "llm/s1_phone_stub_v03.py",
    "llm/s1_phone_goldens_p2c.py", "llm/s1_phone_expect_p2c.py",
    "llm/contracts/s1_v02/golden_manifest.v0.3.schema.json",
)


def package_files(root):
    root = Path(root)
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and p != root / "manifest.json"}


def stored_events(repo):
    def show(path):
        return subprocess.check_output(["git", "-C", str(repo), "show", EVENT_COMMIT + ":" + path])
    manifest = show(EVENT_ROOT + "/producer_manifest.json")
    if sha(manifest) != EVENT_MANIFEST_SHA:
        raise ValueError("stored producer manifest pin mismatch")
    result = {}
    for case in json.loads(manifest)["cases"]:
        for file in case["files"]:
            raw = show(EVENT_ROOT + "/" + file["file"])
            if sha(raw) != file["sha256"] or len(raw) != file["bytes"]:
                raise ValueError("stored event pin mismatch")
            if "delivery" in json.loads(raw):
                raise ValueError("stored body must not contain delivery")
            result[file["file"]] = raw
    return manifest, result


def build_phase2_v03(destination, *, event_repo=ROOT):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("refusing to overwrite an existing dataset")
    blobs, cases, source_files, profiles, layers = {}, [], {}, {}, {}

    def put(path, raw):
        if path in blobs and blobs[path] != raw:
            raise ValueError("fixture collision: " + path)
        blobs[path] = raw
        return path

    def add(cid, layer, inputs, expected, parent=None):
        cases.append({"case_id": cid, "layer": layer, "profile": "e01_phone_demo",
                      "inputs": inputs, "expected": expected, "guards": {},
                      "mutation_of": parent, "expected_source": "manual_literal"})

    # Rebase controls for a self-contained merged package. Expected artifacts are byte copies.
    for folder, digest in PRIOR.items():
        base = ROOT / "tests/llm/fixtures" / folder
        raw_manifest = (base / "manifest.json").read_bytes()
        if sha(raw_manifest) != digest:
            raise ValueError("previous manifest changed: " + folder)
        manifest = json.loads(raw_manifest)
        old_files = package_files(base)
        v02.validate_manifest(raw_manifest, files=old_files)
        prefix = "carried/" + folder + "/"
        source_files.update(manifest["oracles"]["source_files"])
        profiles.update(manifest["profiles"])
        layers.update(manifest["layers"])
        # local_record supports optional sealed bytes from phase 1 as well.
        if "local_record" in layers:
            layers["local_record"] = p1.LAYERS["local_record"]
        controls = {c["inputs"]["controls"]: c for c in manifest["cases"]
                    if "controls" in c["inputs"]}
        for path, raw in old_files.items():
            if path in controls:
                ctl = json.loads(raw)
                if "artifact_files" in ctl:
                    ctl["artifact_files"] = {k: prefix + v for k, v in ctl["artifact_files"].items()}
                if "stub_set" in ctl:
                    ctl["stub_set"] = prefix + ctl["stub_set"]
                if controls[path]["layer"] == "blocked_record":
                    ctl.update(request_artifact_id="request", snapshot_artifact_id="snapshot")
                raw = v02.canonical_bytes(ctl)
            put(prefix + path, raw)
            if path.startswith("bundles/"):
                put(path, raw)
            if folder == "s1_phone_p2_v02" and path.startswith("app_e01/"):
                put(path, raw)
        for case in manifest["cases"]:
            c = copy.deepcopy(case)
            c["inputs"] = {k: prefix + v for k, v in c["inputs"].items()}
            if c["case_id"] in hand.CHANGED:
                c["expected"] = hand.no_record(hand.CHANGED[c["case_id"]])
                c["inputs"].pop("record_expected", None)
            cases.append(c)
    layers["blocked_record"] = dict(layers["blocked_record"], execute=
        "거부 기록 후속 생성기: controls.request_artifact_id와 snapshot_artifact_id를 필수 인자로 "
        "받는다. ID는 문자열 또는 null이며 역할명 추측을 하지 않는다. 실제 bytes가 있으면 해당 ID의 "
        "Ref, 없으면 not_provided. call/event 내부 ID 충돌은 .1, .2 순 첫 빈 ID로 피한다. "
        "기존 신원 거부 뒤 저장 사건을 reader v1으로 읽고 신원 대조; 실패하면 created=false. "
        "그 밖 G5 및 레코드 검사 v0.2는 동일. reason을 제외한 projection sha 대조.")
    layers["stub_set"] = dict(layers["stub_set"], execute=layers["stub_set"]["execute"] +
        ". 기본 및 근거 범위는 (하한, 상한이 null인지, 상한 또는 0) 키로 정렬 후 겹침을 거부한다.")

    # Open/closed bounds, both list orders and both partition paths.
    app = json.loads(blobs["app_e01/app_constants.json"])
    listing = json.loads(blobs["app_e01/stub_set.json"])
    raw_files = {p.removeprefix("app_e01/"): p for p in blobs if p.startswith("app_e01/raw/")}
    for grounded in (False, True):
        for reverse in (False, True):
            cid = "SS3_" + ("grounded" if grounded else "base") + ("_reverse" if reverse else "_open")
            doc = copy.deepcopy(listing)
            chosen = next(c for c in doc["cases"] if
                          (c["guards"]["context_sha256"] is not None if grounded else
                           c["guards"]["context_sha256"] is None and c["guards"]["detection_count_max"] is None))
            chosen["guards"]["detection_count_max"] = None
            twin = copy.deepcopy(chosen)
            twin["case_id"] = "E01_STUB_review_overlap"
            twin["guards"]["detection_count_max"] = twin["guards"]["detection_count_min"]
            doc["cases"].append(twin)
            if reverse:
                doc["cases"].reverse()
            raw = v02.canonical_bytes(doc)
            ctl = {"app": dict(app, stub_set_sha256=sha(raw)), "artifact_files": raw_files}
            add(cid, "stub_set", {"stub_set": put(cid + "/stub_set.json", raw),
                "controls": put(cid + "/controls.json", v02.canonical_bytes(ctl))},
                {"valid": False, "primary_code": "INPUT_INVALID", "stage": "stub_set"})

    event = v02.read_json(hand.hand.STORED_EVENT)
    event["detections"][0]["class_index"] = 100001
    event["detections"][0]["category_id"] = "302"
    add("S3_class_upper_before_category_type", "snapshot",
        {"event": put("S3/event.json", v02.canonical_bytes(event)),
         "controls": put("S3/controls.json", hand.hand.dumps({"class_map": hand.hand.UNIT_MAP,
                                                               "class_map_version": hand.hand.MAP_NAME}))},
        hand.snapshot_result(code="INPUT_INVALID", stage="snapshot"))

    template = next(c for c in cases if c["case_id"] == "R_blocked_ADM_context_fabricated")
    base_ctl = json.loads(blobs[template["inputs"]["controls"]])
    base_art = {k: blobs[p] for k, p in base_ctl["artifact_files"].items()}
    state = json.loads(blobs[template["inputs"]["c_state"]])
    stored = blobs[template["inputs"]["stored_event"]]
    for spec in hand.ROLE_CASES:
        name, rid, sid, variant, _, _ = spec
        cid = "R3_" + name
        call = json.loads(blobs[template["inputs"]["call"]])
        art = {"body": base_art["event"]}
        call["event_body"]["artifact_id"] = "body"
        for role, aid in (("request", rid), ("snapshot", sid)):
            if aid is not None:
                art[aid] = base_art[role]
                call[role]["artifact_id"] = aid
        if variant == "missing_request":
            art.pop(rid)
        elif variant == "missing_snapshot":
            art.pop(sid)
        elif variant == "empty_request":
            art[rid] = b""
        elif variant == "empty_snapshot":
            art[sid] = b""
        if name == "none_roles":
            art.update(request=base_art["request"], snapshot=base_art["snapshot"])
        call_raw = (b"{" if variant in ("parse", "empty_request", "empty_snapshot")
                    else v02.canonical_bytes(call))
        ctl = dict(base_ctl, request_artifact_id=rid, snapshot_artifact_id=sid,
                   artifact_files={k: put(cid + f"/artifact_{i}.bin", raw)
                                   for i, (k, raw) in enumerate(sorted(art.items()))})
        rec, expected = hand.role_record(spec, state=state, stored=stored,
                                        pins=ctl["trusted_pins"], call=call_raw, artifacts=art)
        add(cid, "blocked_record", {"call": put(cid + "/call.bin", call_raw),
            "controls": put(cid + "/controls.json", v02.canonical_bytes(ctl)),
            "c_state": put(cid + "/c_state.json", hand.hand.dumps(state)),
            "stored_event": put(cid + "/stored_event.json", stored),
            "record_expected": put(cid + "/record.json", hand.hand.dumps(rec))}, expected)

    # Stored identity is a separate prerequisite, including parsed but unbound bodies.
    for label in ("not_object", "event_id", "schema_version"):
        cid = "R3_stored_" + label
        broken = json.loads(stored) if label != "not_object" else []
        if label == "event_id":
            broken[label] = "22222222-2222-4222-8222-222222222222"
        elif label == "schema_version":
            broken[label] = "nova508.inspection_event.v0.1"
        inp = dict(template["inputs"])
        inp.pop("record_expected")
        inp["stored_event"] = put(cid + "/stored_event.json", hand.hand.dumps(broken))
        add(cid, "blocked_record", inp, hand.no_record("CROSS_REQUEST_REF", "admission"))

    producer, events = stored_events(event_repo)
    source_files["C_ba5ebec/" + EVENT_ROOT + "/producer_manifest.json"] = sha(producer)
    source_files.update({"C_ba5ebec/" + EVENT_ROOT + "/" + name: sha(raw)
                         for name, raw in events.items()})
    put("stored/producer_manifest.json", producer)
    put("stored/provenance.json", hand.hand.dumps({"commit": EVENT_COMMIT, "path": EVENT_ROOT,
                                                  "producer_manifest_sha256": sha(producer)}))
    layers["snapshot_stored"] = dict(p2.LAYERS["snapshot_c"], execute=
        "ba5ebec 저장형 생산 사건(delivery 없음)을 reader v1으로 투영. snapshot 기대는 손 literal.")
    layers["admission_stored"] = dict(p2.LAYERS["admission_c"], execute=
        "저장형 사건으로 v0.2 admission 후 실제 request의 stub 선택을 봉투 case_id와 대조한다.")
    for index, (file, raw) in enumerate(sorted(events.items())):
        name = file.removesuffix(".json")
        snap = hand.STORED_SNAPSHOTS[name].encode()
        selected = hand.STORED_SELECTED[name]
        event_path = put("stored/" + file, raw)
        ctl = {"class_map": hand.hand.UNIT_MAP, "class_map_version": hand.hand.MAP_NAME}
        cid = "ST3_SNAP_" + name.replace("-", "_")
        add(cid, "snapshot_stored", {"event": event_path,
            "controls": put(cid + "/controls.json", hand.hand.dumps(ctl)),
            "snapshot_expected": put("stored/" + name + ".snapshot.json", snap)}, hand.snapshot_result(snap))
        rid = p2.REQ_PREFIX + f"{900+index:012d}"
        pins = copy.deepcopy(app["pins"])
        pins["fixture_pin"]["case_id"] = selected
        req = v02.canonical_bytes(p2.request_doc(snap, p2.request_context({}), request_id=rid,
                    bundle="e01", policy_sha=pins["generation_pin"]["policy_sha256"]))
        art = {"event": raw, "request": req, "snapshot": snap}
        call = {"schema_version": v02.CALL_VERSION, "snapshot_profile": v02.SNAPSHOT_PROFILE,
                "request_id": rid, "parent_request_id": None, **pins,
                **{k: v02.artifact_ref(a, art[a]) for k, a in
                   (("event_body", "event"), ("request", "request"), ("snapshot", "snapshot"))}}
        cid = "ST3_ADM_" + name.replace("-", "_")
        ctl = {"class_map": hand.hand.UNIT_MAP, "trusted_pins": pins, "used_request_ids": [],
               "stub_set": "app_e01/stub_set.json",
               "artifact_files": {k: put(cid + "/" + k + ".json", v) for k, v in art.items()}}
        add(cid, "admission_stored", {"call": put(cid + "/call.json", v02.canonical_bytes(call)),
            "controls": put(cid + "/controls.json", hand.hand.dumps(ctl))},
            {**hand.snapshot_result(snap), "case_id": selected})

    source_files.update({p: sha((ROOT / p).read_bytes()) for p in SOURCES})
    manifest = {"schema_version": v02.MANIFEST_VERSION, "dataset_version": DATASET,
        "synthetic": True, "deployment": "test_resources_with_app_asset_subset", "reader": p1.READER,
        "oracles": {"L_commit": p2.L_COMMIT, "D_commit": p2.D_COMMIT, "source_files": source_files},
        "profiles": profiles, "layers": layers,
        "files": {p: {"sha256": sha(raw), "size_bytes": len(raw)} for p, raw in sorted(blobs.items())},
        "cases": cases}
    raw = v02.canonical_bytes(manifest)
    v03.validate_manifest(raw, files=blobs)
    destination.mkdir(parents=True, exist_ok=False)
    for path, data in blobs.items():
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (destination / "manifest.json").write_bytes(raw)
    return manifest


def run_case(case, root):
    """Observe inputs only; no expected artifact or manifest expected field is read."""
    root = Path(root).resolve()
    inputs, layer = case["inputs"], case["layer"]
    read = lambda key: (root / inputs[key]).read_bytes()
    if layer == "blocked_record":
        ctl = json.loads(read("controls"))
        record, artifacts = v03.build_blocked_record(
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
        check, _ = p1.observe(lambda: v02.validate_local_record(record, artifacts=artifacts))
        return {"created": True, "primary_code": error["code"], "stage": error["stage"],
                "projection_sha256": sha(v02.canonical_bytes(doc)), "record_check": check}
    if layer == "stub_set":
        ctl = json.loads(read("controls"))
        result, _ = p1.observe(lambda: stub.check_stub_set(read("stub_set"),
            files=p1._artifacts(root, ctl), app=ctl["app"]))
        return result
    if layer == "app_pipeline":
        ctl = json.loads(read("controls"))
        listing = stub.check_stub_set(read("stub_set"), files=p1._artifacts(root, ctl), app=ctl["app"])
        chosen = stub.select_case(listing, v01._plain(v02.read_json(read("request"))))
        entry = next(c for c in listing["cases"] if c["case_id"] == chosen["case_id"])
        ref = entry["raw_output"]
        raw = (root / ctl["artifact_files"][ref["path"]]).read_bytes() if ref else None
        capture = stub.RetrievalCapture(p2._ports(root)[ctl["bundle"]][1])
        with tempfile.TemporaryDirectory() as tmp:
            record, folder = p2.run_analyze(request_raw=read("request"), snapshot_raw=read("snapshot"),
                port=capture, policy=read("policy"), support_rows=[tuple(r) for r in json.loads(read("support"))],
                generator=stub.generator(entry, raw, capture), counter=stub.counter(entry), journal_root=Path(tmp))
            return {"case_id": chosen["case_id"], **p2.pipeline_result(record, folder)}
    if layer == "integer_boundary":
        from server.report.knowledge_v1_validation import KnowledgeV1Error, canonical
        result = p1.run_case(case, root)
        try:
            raw = canonical(json.loads(read("raw")))
            block = {"valid": True, "primary_code": None, "stage": None, "canonical_sha256": sha(raw)}
        except KnowledgeV1Error as exc:
            block = {"valid": False, "primary_code": exc.code, "stage": "knowledge", "canonical_sha256": None}
        return dict(result, d_namespace=block)
    if layer in p1.LAYERS:
        return p1.run_case(case, root)
    if layer in ("snapshot_stored", "admission_stored"):
        case = dict(case, layer={"snapshot_stored": "snapshot_c", "admission_stored": "admission_c"}[layer])
    return p2.run_case(case, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--event-repo", type=Path, default=ROOT)
    parser.add_argument("--observe", type=Path)
    parser.add_argument("--d-snapshot", type=Path)
    args = parser.parse_args()
    if args.observe:
        if args.d_snapshot is None:
            parser.error("--observe requires --d-snapshot")
        p2.check_d_snapshot(args.d_snapshot)
        manifest = json.loads((args.observe / "manifest.json").read_bytes())
        print(json.dumps({c["case_id"]: run_case(c, args.observe) for c in manifest["cases"]}, ensure_ascii=False))
    else:
        if args.output is None:
            parser.error("--output required")
        manifest = build_phase2_v03(args.output, event_repo=args.event_repo)
        print(json.dumps({"cases": len(manifest["cases"]), "manifest_sha256": sha((args.output / "manifest.json").read_bytes())}))


if __name__ == "__main__":
    main()

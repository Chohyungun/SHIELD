"""Closed manifest schemas, semantic cross-checks, existing D loader reuse."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from . import ARMS, MODE
from .core import (
    boolean,
    check_pending,
    ident,
    integer,
    keys,
    parse,
    read_ref,
    ref_schema,
    refs_in,
    require,
    seal,
    sha,
    string,
    syn,
    utc,
)

FILES = (
    "knowledge.json",
    "sources.json",
    "evidence.json",
    "rights.json",
    "approvals.json",
    "manifest.json",
)
ARM_FIELDS = (
    "implementation_commit source_tree_ref template_ref output_schema_ref "
    "base_family_id base_weights_ref sft_weights_ref tokenizer_ref quantization_ref "
    "prompt_bytes_ref generation_config_ref adapter_ref validation_ref support_manifest_ref"
)
REF = ref_schema
TEXT = string
INT = lambda x: integer(x, 0)
COMMIT = lambda x: require(type(x) is str and re.fullmatch("[0-9a-f]{40}", x), "full commit")


def fields(obj, schema, freeze):
    keys(obj, " ".join(schema))
    for name, validator in schema.items():
        check_pending(obj[name], validator, freeze)


def validate_manifest(m, root, *, freeze=False, metadata_only=False):
    keys(
        m,
        "run_id schema_version mode created_at protocol rubric gate_refs dataset composition "
        "arms knowledge retrieval execution people blinding analysis storage readiness",
    )
    require(m["schema_version"] == "nova508.rq3.freeze/v0.1" and m["mode"] == MODE, "mode/version")
    syn(m["run_id"])
    utc(m["created_at"])
    for k in ("protocol", "rubric"):
        check_pending(m[k], REF, freeze)
    require(type(m["gate_refs"]) is list and m["gate_refs"], "gate refs required")
    for r in m["gate_refs"]:
        check_pending(r, REF, freeze)
    d = m["dataset"]
    refnames = [
        "questions",
        "families",
        "splits",
        "support",
        "slot_registry",
        "gold",
        "permitted_evidence",
        "checklist",
        "leakage_audit",
    ]
    keys(
        d,
        " ".join(x + "_ref" for x in refnames) + " planned_questions planned_slots "
        "main_questions qa_questions train_questions val_questions eval_questions split_seed",
    )
    for k in refnames:
        check_pending(d[k + "_ref"], REF, freeze)
    expected = {
        "planned_questions": 150,
        "planned_slots": 600,
        "main_questions": 60,
        "qa_questions": 90,
        "train_questions": 525,
        "val_questions": 75,
        "eval_questions": 150,
        "split_seed": 0,
    }
    for k, v in expected.items():
        integer(d[k])
        require(d[k] == v, k)
    c = m["composition"]
    keys(c, "proposed actual cause_unknown_required cause_section_not_applicable")
    require(c["proposed"] == {"A": 60, "B": 30, "C": 30, "D": 30}, "proposal counts")
    fields(c["actual"], dict.fromkeys("ABCD", INT), freeze)
    for k in ("cause_unknown_required", "cause_section_not_applicable"):
        check_pending(c[k], INT, freeze)
    keys(m["arms"], " ".join(ARMS))
    for arm, a in m["arms"].items():
        keys(a, ARM_FIELDS)
        for name, p in a.items():
            na = (
                (
                    arm == "template"
                    and name
                    in {
                        "base_family_id",
                        "base_weights_ref",
                        "sft_weights_ref",
                        "tokenizer_ref",
                        "quantization_ref",
                        "prompt_bytes_ref",
                        "generation_config_ref",
                    }
                )
                or (arm != "template" and name == "template_ref")
                or (arm != "rag_sft" and name == "sft_weights_ref")
            )
            validator = (
                COMMIT
                if name == "implementation_commit"
                else (ident if name == "base_family_id" else REF)
            )
            check_pending(p, validator, freeze, na)
    for field in (
        "base_family_id",
        "base_weights_ref",
        "tokenizer_ref",
        "quantization_ref",
        "prompt_bytes_ref",
        "generation_config_ref",
    ):
        require(
            all(m["arms"][a][field] == m["arms"]["base_llm"][field] for a in ARMS[1:]),
            "generation common settings: " + field,
        )
    k = m["knowledge"]
    keys(
        k,
        "files expected_manifest_sha256 knowledge_version approval_policy_ref purpose "
        "audience release_ref loader_commit synthetic real_approved_count",
    )
    keys(k["files"], " ".join(FILES))
    for r in k["files"].values():
        check_pending(r, REF, freeze)
    for name in (
        "expected_manifest_sha256",
        "knowledge_version",
        "approval_policy_ref",
        "purpose",
        "audience",
        "release_ref",
        "loader_commit",
    ):
        check_pending(
            k[name],
            sha
            if name == "expected_manifest_sha256"
            else (REF if name == "release_ref" else COMMIT if name == "loader_commit" else TEXT),
            freeze,
        )
    require(k["synthetic"] is True and k["real_approved_count"] == 0, "synthetic knowledge only")
    integer(k["real_approved_count"])
    r = m["retrieval"]
    fields(
        r,
        dict.fromkeys(
            [
                "encoder_ref",
                "tokenizer_ref",
                "chunk_ref",
                "index_ref",
                "query_ref",
                "config_ref",
                "ordered_snapshot_ref",
                "rag_snapshot_ref",
                "rag_sft_snapshot_ref",
            ],
            REF,
        )
        | {"version": TEXT},
        freeze,
    )
    require(
        r["rag_snapshot_ref"] == r["rag_sft_snapshot_ref"] == r["ordered_snapshot_ref"],
        "RAG snapshot identity/order",
    )
    fields(
        m["execution"],
        dict.fromkeys(
            ["device", "os", "runtime", "delegate", "warm_cold_policy", "clock_unit", "stratum"],
            TEXT,
        )
        | dict.fromkeys(["threads", "concurrency"], lambda x: integer(x, 1))
        | dict.fromkeys(["resource_gate_ref", "sequence_ref", "failure_resume_ref"], REF),
        freeze,
    )
    require(m["execution"]["clock_unit"]["value"] in (None, "ms"), "clock unit")
    people = m["people"]
    keys(people, "reviewers adjudicator custodian executor")
    require(type(people["reviewers"]) is list and len(people["reviewers"]) == 2, "two reviewers")
    actors = [*people["reviewers"], people["adjudicator"], people["custodian"], people["executor"]]
    ids = []
    for p in actors:
        keys(
            p,
            "private_id name role expertise knowledge_author model_developer concurrent_roles "
            "available_minutes synthetic_actor",
        )
        for name in ("private_id", "name", "role", "expertise"):
            check_pending(p[name], syn if name in ("private_id", "name") else TEXT, freeze)
        for name in ("knowledge_author", "model_developer"):
            boolean(p[name])
        require(p["synthetic_actor"] is True, "SYN actor only")
        require(type(p["concurrent_roles"]) is list, "roles list")
        for role in p["concurrent_roles"]:
            ident(role)
        check_pending(p["available_minutes"], INT, freeze)
        ids.append(p["private_id"]["value"])
    require(None in ids[:3] or len(set(ids[:3])) == 3, "independent reviewers/adjudicator")
    fields(
        m["blinding"],
        dict.fromkeys(["private_key_ref", "plan_ref", "decode_ref", "blocks_ref"], REF)
        | dict.fromkeys(["algorithm_version", "stage_policy", "support_audit_policy"], TEXT)
        | {"seed": INT},
        freeze,
    )
    require(m["blinding"]["seed"]["value"] in (None, 0), "seed zero")
    a = m["analysis"]
    keys(a, "implementation_ref environment_ref primary_pairs metrics scopes bootstrap rules_ref")
    for name in ("implementation_ref", "environment_ref", "rules_ref"):
        check_pending(a[name], REF, freeze)
    from itertools import combinations

    require(a["primary_pairs"] == [list(p) for p in combinations(ARMS, 2)], "all primary pairs")
    require(
        a["metrics"] == ["M", "E"] and a["scopes"] == ["MAIN_REPORT", "ALL_GENERATIVE", "EXTRA_QA"],
        "analysis scope/metric",
    )
    keys(a["bootstrap"], "seed reps level method quantile")
    integer(a["bootstrap"]["seed"], 0)
    integer(a["bootstrap"]["reps"], 1)
    require(
        a["bootstrap"]
        == {
            "seed": 0,
            "reps": 10000,
            "level": "0.95",
            "method": "percentile",
            "quantile": "linear_type7",
        },
        "bootstrap contract",
    )
    fields(
        m["storage"],
        dict.fromkeys(
            [
                "admin_root",
                "reviewer_root",
                "raw_root",
                "ledger_root",
                "analysis_root",
                "access_policy",
                "retention_policy",
                "closing_policy",
            ],
            TEXT,
        ),
        freeze,
    )
    keys(m["readiness"], "pending_items approval_reasons")
    for k2 in m["readiness"]:
        require(type(m["readiness"][k2]) is list, "readiness list")
        for item in m["readiness"][k2]:
            string(item)
    require(
        not freeze or not any(m["readiness"].values()), "readiness pending", "RQ3_FREEZE_INCOMPLETE"
    )
    # Every supplied ref is checked even in drafts; no repair or recalculated acceptance.
    for ref in refs_in(m):
        read_ref(root, ref)
    if d["questions_ref"]["value"] is not None:
        questions = parse(read_ref(root, d["questions_ref"]["value"]))
        validate_questions(questions, root, metadata_only=metadata_only)
        evals = [q for q in questions if q["split"] == "eval"]
        require(
            Counter(q["split"] for q in questions) == {"train": 525, "val": 75, "eval": 150},
            "split counts",
        )
        require(Counter(q["task_type"] for q in evals) == {"report": 60, "qa": 90}, "task counts")
        if d["gold_ref"]["value"] is not None:
            gold = parse(read_ref(root, d["gold_ref"]["value"]))
            keys(
                gold,
                "schema_version reference_text hold_required_qa_ids unnecessary_hold_eligible_qa_ids",
            )
            require(gold["schema_version"] == "nova508.rq3.gold/v0.1", "gold version")
            string(gold["reference_text"])
            for name in ("hold_required_qa_ids", "unnecessary_hold_eligible_qa_ids"):
                require(
                    type(gold[name]) is list and len(gold[name]) == len(set(gold[name])),
                    "gold duplicate IDs",
                )
                require(set(gold[name]) <= {q["qa_id"] for q in evals}, "gold IDs outside eval")
            require(
                set(gold["hold_required_qa_ids"])
                == {q["qa_id"] for q in evals if q["cause_unknown_required"]},
                "hold gold manifest mismatch",
            )
            require(
                not set(gold["hold_required_qa_ids"])
                & set(gold["unnecessary_hold_eligible_qa_ids"]),
                "overlapping hold gold sets",
            )
        for name, observed in [
            ("cause_unknown_required", sum(q["cause_unknown_required"] for q in evals)),
            ("cause_section_not_applicable", sum(q["cause_section_not_applicable"] for q in evals)),
        ]:
            require(c[name]["value"] in (None, observed), "composition " + name)
        for name in "ABCD":
            require(
                c["actual"][name]["value"] in (None, sum(q["stratum"] == name for q in evals)),
                "stratum count",
            )
        registry = d["slot_registry_ref"]["value"]
        if registry is not None:
            validate_registry(parse(read_ref(root, registry)), evals, m["run_id"])
    if freeze:
        import platform
        import sys

        import numpy as np

        from .core import committed_identity, runtime_identity

        checked_sources = set()
        for arm in m["arms"].values():
            commit = arm["implementation_commit"]["value"]
            source_ref = arm["source_tree_ref"]["value"]
            identity = (commit, source_ref["sha256"])
            if identity in checked_sources:
                continue
            sources = parse(read_ref(root, source_ref))
            require(type(sources) is list and sources, "source tree entries")
            for entry in sources:
                keys(entry, "path sha256 size_bytes")
                string(entry["path"])
                sha(entry["sha256"])
                integer(entry["size_bytes"], 0)
            require(
                sources
                == committed_identity(
                    Path(__file__).resolve().parents[1], commit, [e["path"] for e in sources]
                ),
                "source differs from implementation commit",
                "RQ3_PIN_MISMATCH",
            )
            checked_sources.add(identity)

        require(
            parse(read_ref(root, m["analysis"]["implementation_ref"]["value"]))
            == runtime_identity(Path(__file__).resolve().parents[1]),
            "running implementation differs from frozen source bytes",
            "RQ3_PIN_MISMATCH",
        )
        environment = parse(read_ref(root, m["analysis"]["environment_ref"]["value"]))
        require(
            environment
            == {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "new_dependencies": 0,
            },
            "runtime differs from frozen environment",
            "RQ3_PIN_MISMATCH",
        )
        require(
            k["loader_commit"]["value"] == "adea206aef9808386cfee07f853d50ceb816d057",
            "D loader pin",
        )
        require(
            k["expected_manifest_sha256"]["value"]
            == k["files"]["manifest.json"]["value"]["sha256"],
            "external pin",
        )
        bundle_paths = [Path(v["value"]["relative_path"]) for v in k["files"].values()]
        require(
            len({p.parent for p in bundle_paths}) == 1
            and {p.name for p in bundle_paths} == set(FILES),
            "six bundle paths",
        )
        from server.report.knowledge_v1 import load_knowledge_v1

        kb = load_knowledge_v1(
            Path(root) / bundle_paths[0].parent,
            k["expected_manifest_sha256"]["value"],
            k["approval_policy_ref"]["value"],
            k["purpose"]["value"],
            allow_synthetic=True,
        )
        require(
            kb.manifest["synthetic"] is True
            and kb.manifest["knowledge_version"] == k["knowledge_version"]["value"]
            and kb.manifest["audience"] == k["audience"]["value"],
            "bundle identity",
        )
        from .schedule import SYN_KEY, make_plan, registry

        require(
            parse(read_ref(root, d["slot_registry_ref"]["value"])) == registry(evals, m["run_id"]),
            "registry and plan identities differ",
        )
        require(
            read_ref(root, m["blinding"]["private_key_ref"]["value"]) == SYN_KEY,
            "test SYN key only",
        )
        require(
            m["blinding"]["algorithm_version"]["value"] == "rq3-order-v1"
            and m["blinding"]["stage_policy"]["value"] == "MAIN_REPORT_then_EXTRA_QA"
            and m["blinding"]["support_audit_policy"]["value"] == "after_content_locks",
            "blinding policy version",
        )
        plan = parse(read_ref(root, m["blinding"]["plan_ref"]["value"]))
        reproduced = make_plan(
            evals, ids[:2], m["run_id"], plan["capacity"], plan["available_blocks"]
        )
        require(plan == reproduced, "plan not reproducible")
        for reviewer in people["reviewers"]:
            reviewer_id = reviewer["private_id"]["value"]
            planned_minutes = sum(
                block["planned_minutes"]
                for block in plan["blocks"]
                if block["reviewer_id"] == reviewer_id
            )
            require(
                reviewer["available_minutes"]["value"] >= planned_minutes,
                "reviewer availability below planned minutes",
                "RQ3_FREEZE_INCOMPLETE",
            )
        require(
            parse(read_ref(root, m["blinding"]["decode_ref"]["value"])) == plan["decode"],
            "decode mismatch",
        )
        require(
            parse(read_ref(root, m["blinding"]["blocks_ref"]["value"])) == plan["blocks"],
            "blocks mismatch",
        )
    return m


def validate_questions(rows, root, *, metadata_only=False):
    require(type(rows) is list and rows, "questions")
    seen, families = set(), {}
    for q in rows:
        keys(
            q,
            "qa_id family_id split task_type stratum common_scope source_origin "
            "cause_unknown_required cause_section_not_applicable input_ref permitted_evidence_ref "
            "sealed_gold_ref blinded_checklist_ref support",
        )
        syn(q["qa_id"])
        syn(q["family_id"])
        require(q["qa_id"] not in seen, "duplicate qa")
        seen.add(q["qa_id"])
        require(
            q["split"] in ("train", "val", "eval")
            and q["task_type"] in ("report", "qa")
            and q["stratum"] in "ABCD",
            "question enum",
        )
        require(
            families.setdefault(q["family_id"], q["split"]) == q["split"], "family split leakage"
        )
        require(q["source_origin"] == "new_SYN_authored", "only fresh SYN source")
        string(q["common_scope"])
        boolean(q["cause_unknown_required"])
        boolean(q["cause_section_not_applicable"])
        for name in (
            "input_ref",
            "permitted_evidence_ref",
            "sealed_gold_ref",
            "blinded_checklist_ref",
        ):
            ref_schema(q[name])
            if not metadata_only:
                read_ref(root, q[name])
        keys(q["support"], " ".join(ARMS))
        for arm, support in q["support"].items():
            keys(support, "supported reason")
            boolean(support["supported"])
            supported = not (arm == "template" and q["task_type"] == "qa")
            require(support["supported"] == supported, "support contract")
            require(
                support["reason"] is None if supported else bool(support["reason"]),
                "support reason",
            )


def validate_registry(rows, questions, run):
    require(len(rows) == 600, "600 slots")
    expected = {(q["qa_id"], a): q for q in questions for a in ARMS}
    slots, attempts, plans = set(), set(), set()
    for row in rows:
        keys(row, "run_id qa_id arm slot_id planned_first_attempt_id supported stage plan_entry_id")
        q = expected.pop((row["qa_id"], row["arm"]), None)
        require(q is not None and row["run_id"] == run, "slot identity")
        for k, seen in [
            ("slot_id", slots),
            ("planned_first_attempt_id", attempts),
            ("plan_entry_id", plans),
        ]:
            syn(row[k])
            require(row[k] not in seen, "duplicate " + k)
            seen.add(row[k])
        require(row["supported"] == q["support"][row["arm"]]["supported"], "slot support")
        require(
            row["stage"] == ("MAIN_REPORT" if q["task_type"] == "report" else "EXTRA_QA"),
            "slot stage",
        )
    require(not expected, "missing slots")


def freeze_manifest(root, manifest_ref, seal_path="freeze_seal.json"):
    m = parse(read_ref(root, manifest_ref))
    validate_manifest(m, root, freeze=True)
    all_refs = [manifest_ref, *refs_in(m)]
    return seal(root, seal_path, "freeze", all_refs, metadata={"run_id": m["run_id"]})

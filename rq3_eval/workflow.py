"""Seal-checked workflow used by CLI; all mutating outputs are exclusive new files."""

from .core import canonical, digest, parse, put, read_ref, require, seal, verify_seal
from .execution import validate_execution
from .ledger import append, inspect
from .manifest import validate_manifest
from .metrics import execution_metrics
from .scoring import score_state
from .statistics import comparison_tables, validate_exclusions


def context(root, freeze):
    fs = verify_seal(root, freeze["relative_path"], freeze["sha256"])
    require(fs["kind"] == "freeze", "freeze seal kind")
    manifest = parse(read_ref(root, fs["refs"][0]))
    validate_manifest(manifest, root, freeze=True)

    def value(section, key):
        return parse(read_ref(root, manifest[section][key]["value"]))

    return manifest, value("dataset", "slot_registry_ref"), value("blinding", "plan_ref")


def append_execution(root, freeze, record, checkpoint=None):
    m, slots, _ = context(root, freeze)
    records = inspect(root, "execution", checkpoint)
    require(record["run_id"] == m["run_id"], "execution run")
    validate_execution(records + [record], slots, root)
    return append(root, "execution", record, record["event_id"], record["event_at"], checkpoint)


def output_seal(root, freeze, checkpoint, name="output_seal.json"):
    _, slots, _ = context(root, freeze)
    records = inspect(root, "execution", checkpoint)
    attempts, _requests = validate_execution(records, slots, root)
    refs = []
    for a in attempts.values():
        refs.extend(r for r in (a["raw"], a["validation"]) if r is not None)
    return seal(
        root,
        name,
        "output",
        refs,
        (freeze, checkpoint),
        metadata={"execution_checkpoint": checkpoint},
    )


def scoring_context(root, freeze, output):
    m, slots, plan = context(root, freeze)
    out = verify_seal(root, output["relative_path"], output["sha256"])
    require(out["kind"] == "output" and freeze in out["parents"], "output lineage")
    records = inspect(root, "execution", out["metadata"]["execution_checkpoint"])
    attempts, requests = validate_execution(records, slots, root)
    qs = {q["qa_id"]: q for q in parse(read_ref(root, m["dataset"]["questions_ref"]["value"]))}
    raws, pins = {}, {}
    from .core import pending

    for s in slots:
        q = qs[s["qa_id"]]
        a = attempts.get(s["planned_first_attempt_id"])
        rawref = a["raw"] if a else None
        raws[s["slot_id"]] = read_ref(root, rawref) if rawref else None
        pins[s["slot_id"]] = {
            "freeze_sha256": freeze["sha256"],
            "output_sha256": output["sha256"],
            "rubric_sha256": m["rubric"]["value"]["sha256"],
            "raw": pending(rawref, detail="SYN first raw absent"),
            "neutral_input": q["input_ref"],
            "checklist": q["blinded_checklist_ref"],
            "evidence": q["permitted_evidence_ref"],
        }
    rules = parse(read_ref(root, m["rubric"]["value"]))
    return m, slots, plan, attempts, requests, qs, raws, pins, rules


def append_score(root, freeze, output, record, checkpoint=None):
    m, _slots, plan, attempts, _requests, _qs, raws, pins, rules = scoring_context(
        root, freeze, output
    )
    records = inspect(root, "scores", checkpoint)
    check_score_execution(records + [record], plan, attempts)
    if record.get("provenance", {}).get("role") == "adjudicator":
        require(
            record["reviewer_id"] == m["people"]["adjudicator"]["private_id"]["value"],
            "designated adjudicator",
        )
    if record.get("record_kind") == "close_round":
        require(
            record["reviewer_id"] == m["people"]["custodian"]["private_id"]["value"],
            "designated custodian",
        )
    score_state(records + [record], plan, root, raws, pins, rules)
    event_at = record.get("event_at") or record["timing"]["submitted_at"]
    # Separate single-writer actor journals. The private coordinator ledger pins their tips.
    directory = "actors/" + record["reviewer_id"]
    parents = (
        verify_seal(root, checkpoint["relative_path"], checkpoint["sha256"])["parents"]
        if checkpoint
        else []
    )
    previous = [p for p in parents if p["relative_path"].startswith(directory + "-checkpoints/")]
    require(len(previous) <= 1, "duplicate actor checkpoint")
    actor_tip = append(
        root, directory, record, record["record_id"], event_at, previous[0] if previous else None
    )
    return append(
        root,
        "scores",
        record,
        record["record_id"],
        event_at,
        checkpoint,
        parents=[p for p in parents if p not in previous] + [actor_tip],
        chronological=False,
    )


def score_seal(root, freeze, output, checkpoint, name="score_seal.json"):
    _, _, plan, attempts, _, _, raws, pins, rules = scoring_context(root, freeze, output)
    records = inspect(root, "scores", checkpoint)
    check_score_execution(records, plan, attempts)
    state = score_state(records, plan, root, raws, pins, rules)
    require(
        state["closed"] is not None, "close complete or interrupted round explicitly before decode"
    )
    return seal(
        root,
        name,
        "score",
        [],
        (freeze, output, checkpoint),
        metadata={"score_checkpoint": checkpoint, "close_record": state["closed"]["record_id"]},
    )


def check_score_execution(records, plan, attempts):
    for record in records:
        if "blind_id" not in record:
            continue
        a = plan["decode"].get(record["blind_id"])
        require(a is not None, "blind assignment")
        attempt = attempts.get(a["planned_first_attempt_id"])
        if attempt is None or (attempt["raw"] is None and not attempt["terminal"]):
            require(
                record["record_kind"] == "independent_draft"
                and all(record[k]["status"] == "pending" for k in ("M", "E")),
                "unstarted/incomplete is pending, not NA/failure",
            )


def aggregate(root, freeze, output, scores, exclusion_seal, directory):
    m, slots, plan, attempts, requests, questions, raws, pins, rules = scoring_context(
        root, freeze, output
    )
    score = verify_seal(root, scores["relative_path"], scores["sha256"])
    require(
        score["kind"] == "score" and freeze in score["parents"] and output in score["parents"],
        "score lineage",
    )
    records = inspect(root, "scores", score["metadata"]["score_checkpoint"])
    check_score_execution(records, plan, attempts)
    state = score_state(records, plan, root, raws, pins, rules)
    require(state["closed"] is not None, "round must close before aggregate/decode")
    ex = verify_seal(root, exclusion_seal["relative_path"], exclusion_seal["sha256"])
    require(ex["kind"] == "exclusion" and freeze in ex["parents"], "exclusion lineage")
    exclusions = []
    for ref in ex["refs"]:
        exclusions.extend(parse(read_ref(root, ref)))
    evals = [q for q in questions.values() if q["split"] == "eval"]
    excluded, reasons = validate_exclusions(exclusions, evals, root)
    reviewers = list(plan["public"])
    rows = []

    def values(rec):
        return {k: rec[k] for k in ("M", "E")} | {"category_counts": rec["M"]["category_counts"]}

    for q in evals:
        row = {
            "qa_id": q["qa_id"],
            "family_id": q["family_id"],
            "stratum": m["execution"]["stratum"]["value"],
            "stage": "MAIN_REPORT" if q["task_type"] == "report" else "EXTRA_QA",
            "scores": {},
            "independent": {r: {} for r in reviewers},
            "amended_independent": {r: {} for r in reviewers},
            "reviewer_pair": reviewers,
        }
        for s in (s for s in slots if s["qa_id"] == q["qa_id"]):
            if s["slot_id"] in state["decisions"]:
                row["scores"][s["arm"]] = values(state["decisions"][s["slot_id"]])
            for bid, rec in state["originals"].items():
                if plan["decode"][bid]["slot_id"] == s["slot_id"]:
                    row["independent"][rec["reviewer_id"]][s["arm"]] = values(rec)
                    row["amended_independent"][rec["reviewer_id"]][s["arm"]] = values(
                        state["amended"].get(bid, rec)
                    )
        rows.append(row)
    pending_decisions = sum(
        any(rec[k]["status"] == "pending" for k in ("M", "E"))
        for rec in state["decisions"].values()
    )
    completed_decisions = len(state["decisions"]) - pending_decisions
    missing_decisions = sum(s["supported"] for s in slots) - len(state["decisions"])
    provisional = (
        state["missing_content"] > 0
        or pending_decisions > 0
        or missing_decisions > 0
        or not state["support_audit_complete"]
    )
    tables = comparison_tables(rows, excluded, provisional)
    gold = parse(read_ref(root, m["dataset"]["gold_ref"]["value"]))
    hold = [s["slot_id"] for s in slots if s["qa_id"] in gold["hold_required_qa_ids"]]
    unnecessary = [
        s["slot_id"] for s in slots if s["qa_id"] in gold["unnecessary_hold_eligible_qa_ids"]
    ]
    assessments = {
        slot: dict(
            rec["checks"]["hold_assessment"],
            provenance={
                "record_id": rec["record_id"],
                "sha256": digest(canonical(rec)),
                "parent_record_sha256": rec["provenance"]["parent_record_sha256"],
            },
        )
        for slot, rec in state["decisions"].items()
    }
    metrics = {}
    for scope in ("ALL", "MAIN_REPORT", "EXTRA_QA"):
        for arm in ("ALL", "template", "base_llm", "rag", "rag_sft"):
            subset = [
                s
                for s in slots
                if (scope == "ALL" or s["stage"] == scope) and (arm == "ALL" or s["arm"] == arm)
            ]
            metrics[f"{scope}/{arm}"] = execution_metrics(
                subset,
                attempts,
                requests,
                hold_gold=hold,
                hold_assessments=assessments,
                unnecessary_hold_eligible=unnecessary,
                excluded=excluded,
            )
    payload = {
        "mode": "synthetic_dry_run",
        "run_id": m["run_id"],
        "provisional": provisional,
        "planned_slots": 600,
        "missing_independent_content": state["missing_content"],
        "decisions": completed_decisions,
        "pending_decisions": pending_decisions,
        "missing_decisions": missing_decisions,
        "amendments": len(state["amended"]),
        "support_audit_complete": state["support_audit_complete"],
        "exclusions": reasons,
        "comparison_tables": tables,
        "execution": metrics,
        "decode_audit": {
            "custodian": m["people"]["custodian"]["private_id"]["value"],
            "closed_at": state["closed"]["event_at"],
            "decode_sha256": m["blinding"]["decode_ref"]["value"]["sha256"],
        },
    }
    ref = put(root, directory + "/aggregate.json", payload, statistics=True)
    analysis_seal = seal(
        root,
        directory + "/analysis_seal.json",
        "analysis",
        [ref],
        (freeze, output, scores, exclusion_seal),
    )
    return analysis_seal

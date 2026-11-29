"""Structural validation of human judgments; never infer semantic scores from text."""

import json
from collections import Counter

from .core import (
    boolean,
    check_pending,
    digest,
    integer,
    keys,
    read_ref,
    ref_schema,
    require,
    sha,
    string,
    syn,
    utc,
)
from .locations import JSONLocations, overlaps

CATEGORIES = ("fact", "evidence", "uncertainty", "required_content", "structure")
NA = ("not_supported", "no_output", "not_editable")
RULES = {"SYN-R0": 0, "SYN-R1": 1, "SYN-R2": 2, "SYN-R3": 3}
KINDS = (
    "independent_draft",
    "independent_submitted",
    "independent_amendment",
    "adjudicated",
    "consensus_link",
)


def pointer_value(raw, pointer):
    return JSONLocations(raw).resolve(pointer)[0]


def validate_score(s, root, raw, rules):
    keys(
        s,
        "schema_version record_id run_id reviewer_id blind_id block_id record_kind revision "
        "supersedes source_refs timing M E checks corrected_draft provenance",
    )
    require(
        s["schema_version"] == "nova508.rq3.score/v0.1" and s["record_kind"] in KINDS,
        "score version/kind",
    )
    for k in ("record_id", "run_id", "reviewer_id"):
        syn(s[k])
    sha(s["blind_id"])
    sha(s["block_id"])
    integer(s["revision"], 1)
    if s["supersedes"] is not None:
        syn(s["supersedes"])
    src = s["source_refs"]
    keys(src, "freeze_sha256 output_sha256 rubric_sha256 raw neutral_input checklist evidence")
    for k in ("freeze_sha256", "output_sha256", "rubric_sha256"):
        sha(src[k])
    rawref = check_pending(src["raw"], ref_schema)
    require((rawref is None) == (raw is None), "raw presence")
    if rawref:
        require(read_ref(root, rawref) == raw, "score raw changed")
    for k in ("neutral_input", "checklist", "evidence"):
        read_ref(root, src[k])
    t = s["timing"]
    keys(t, "opened_at submitted_at pause_intervals active_ms method")
    opened, submitted = utc(t["opened_at"]), utc(t["submitted_at"])
    require(submitted >= opened, "score timing")
    integer(t["active_ms"], 0)
    require(t["method"] == "utc_interval_minus_pauses", "timing method")
    elapsed = int((submitted - opened).total_seconds() * 1000)
    pause = 0
    previous = opened
    for p in t["pause_intervals"]:
        keys(p, "start end")
        start, end = utc(p["start"]), utc(p["end"])
        require(previous <= start <= end <= submitted, "pause interval")
        pause += int((end - start).total_seconds() * 1000)
        previous = end
    require(t["active_ms"] == elapsed - pause, "active time mismatch")
    m, e = s["M"], s["E"]
    keys(m, "status value edits category_counts full_rewrite_required na_reason")
    keys(e, "status value rubric_rule_ids rationale evidence_links located_claims na_reason")
    for name, metric in [("M", m), ("E", e)]:
        require(metric["status"] in ("scored", "NA", "pending"), "metric status")
        if metric["status"] == "scored":
            integer(metric["value"], 0, 3 if name == "E" else 2**53 - 1)
            require(metric["na_reason"] is None, "numeric NA reason")
        else:
            require(metric["value"] is None, "NA/pending is not zero")
            require(
                metric["na_reason"] in NA
                if metric["status"] == "NA"
                else metric["na_reason"] is None,
                "NA reason",
            )
    boolean(m["full_rewrite_required"])
    if m["full_rewrite_required"]:
        require(
            all(x["status"] == "NA" and x["na_reason"] == "not_editable" for x in (m, e)),
            "full rewrite only not editable",
        )
    if any(x["na_reason"] == "not_editable" for x in (m, e)):
        require(m["full_rewrite_required"], "not editable requires full rewrite")
    if raw is None or raw == b"":
        require(all(x["status"] != "scored" for x in (m, e)), "missing raw numeric score")
        require(
            all(
                x["status"] == "pending" or x["na_reason"] in ("no_output", "not_supported")
                for x in (m, e)
            ),
            "missing raw NA reason",
        )
    else:
        require(all(x["na_reason"] != "no_output" for x in (m, e)), "nonempty raw no_output")
    keys(m["category_counts"], " ".join(CATEGORIES))
    for value in m["category_counts"].values():
        integer(value, 0)
    seen_ids, seen_units, counts = set(), set(), Counter()
    seen_changes, seen_extents = set(), []
    json_locations = None
    shared_location = False
    require(type(m["edits"]) is list, "edits array")
    for edit in m["edits"]:
        keys(
            edit,
            "edit_id unit_key location operation before after category rationale checklist_refs evidence_refs",
        )
        syn(edit["edit_id"])
        string(edit["unit_key"])
        string(edit["rationale"])
        require(edit["edit_id"] not in seen_ids, "duplicate edit ID")
        seen_ids.add(edit["edit_id"])
        require(
            edit["operation"] in ("insert", "delete", "replace") and edit["category"] in CATEGORIES,
            "edit enum",
        )
        require(
            type(edit["before"]) is str
            and type(edit["after"]) is str
            and edit["before"] != edit["after"],
            "no-op edit",
        )
        loc = edit["location"]
        keys(loc, "raw_sha256 kind start end pointer quote")
        require(raw is not None and loc["raw_sha256"] == digest(raw), "edit raw identity")
        require(loc["quote"] == edit["before"], "edit quote/before")
        if loc["kind"] == "utf8_bytes":
            integer(loc["start"], 0)
            integer(loc["end"], loc["start"], len(raw))
            require(loc["pointer"] is None, "byte location pointer")
            try:
                raw[: loc["start"]].decode("utf-8")
                raw[loc["end"] :].decode("utf-8")
                actual = raw[loc["start"] : loc["end"]].decode("utf-8")
            except UnicodeError:
                require(False, "UTF-8 boundary")
            require(actual == loc["quote"], "raw quote mismatch")
            span = extent = (loc["start"], loc["end"])
        else:
            require(
                loc["kind"] == "json_pointer" and loc["start"] is None and loc["end"] is None,
                "location kind",
            )
            if json_locations is None:
                json_locations = JSONLocations(raw)
            value, span, extent = json_locations.resolve(loc["pointer"])
            actual = (
                value
                if type(value) is str
                else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            )
            require(actual == loc["quote"], "pointer quote")
        unit = (edit["unit_key"], *span)
        require(unit not in seen_units, "repeated modification of same unit")
        seen_units.add(unit)
        # Both quotes were checked above. The original span identifies their common
        # preimage even when JSON escapes/whitespace give it different spellings.
        change = (*span, edit["operation"], edit["after"])
        require(change not in seen_changes, "duplicate correction")
        seen_changes.add(change)
        shared_location = shared_location or any(overlaps(extent, other) for other in seen_extents)
        seen_extents.append(extent)
        if edit["operation"] == "insert":
            require(edit["before"] == "", "insertion before")
        if edit["operation"] == "delete":
            require(edit["after"] == "", "deletion after")
        for ref in edit["checklist_refs"] + edit["evidence_refs"]:
            read_ref(root, ref)
        counts[edit["category"]] += 1
    require(all(m["category_counts"][k] == counts[k] for k in CATEGORIES), "category counts")
    require(m["value"] == len(m["edits"]) if m["status"] == "scored" else not m["edits"], "M count")
    require(type(e["rubric_rule_ids"]) is list, "rules list")
    if e["status"] == "scored":
        require(
            e["rubric_rule_ids"] and all(r in rules for r in e["rubric_rule_ids"]), "rubric rules"
        )
        require(
            e["value"] == min(rules[r] for r in e["rubric_rule_ids"]), "E minimum applicable rule"
        )
        string(e["rationale"])
    for ref in e["evidence_links"]:
        read_ref(root, ref)
    require(type(e["located_claims"]) is list, "located claims list")
    for claim in e["located_claims"]:
        keys(claim, "raw_sha256 quote rationale")
        require(
            raw is not None
            and claim["raw_sha256"] == digest(raw)
            and claim["quote"].encode() in raw,
            "E first-raw claim",
        )
        string(claim["rationale"])
    keys(
        s["checks"],
        "required_content numbers hold unknown_scope sources ambiguity_flags possible_unblinding hold_assessment",
    )
    for name in ("required_content", "numbers", "hold", "unknown_scope", "sources"):
        keys(s["checks"][name], "verdict rationale")
        require(s["checks"][name]["verdict"] in ("pass", "fail", "NA", "pending"), "check verdict")
        string(s["checks"][name]["rationale"])
    require(type(s["checks"]["ambiguity_flags"]) is list, "flags")
    if shared_location:
        require(
            "shared_edit_location" in s["checks"]["ambiguity_flags"],
            "shared edit location requires review flag",
        )
        require(s["record_kind"] != "consensus_link", "shared edit location requires adjudication")
    boolean(s["checks"]["possible_unblinding"])
    hold = s["checks"]["hold_assessment"]
    keys(hold, "appropriate_hold unsupported_claim unnecessary_hold rationale")
    string(hold["rationale"])
    for name in ("appropriate_hold", "unsupported_claim", "unnecessary_hold"):
        if hold[name] is not None:
            boolean(hold[name])
    corrected = check_pending(s["corrected_draft"], ref_schema, na=True)
    if corrected:
        read_ref(root, corrected)
    p = s["provenance"]
    keys(p, "role parent_record_sha256 prev_event_sha256 amendment_reason decision_reason")
    require(p["role"] in ("reviewer", "adjudicator"), "score role")
    for h in p["parent_record_sha256"]:
        sha(h)
    if p["prev_event_sha256"] is not None:
        sha(p["prev_event_sha256"])
    return s


def judgments_equal(a, b):
    # Differences in flags/located edits are retained; required checks and all statuses adjudicated.
    return all(a[k] == b[k] for k in ("M", "E", "checks"))


def score_state(records, plan, root, raw_by_slot, source_pins, rules=RULES):
    """Replay before accepting submit/view/aggregate. Amendments never replace originals."""
    from .core import canonical

    by_id, originals, latest, decisions, locks, amended = {}, {}, {}, {}, set(), {}
    closed = None
    previous = None
    block_states = {}
    reviewers = list(plan["public"])
    all_supported = {bid for bid in plan["decode"]}
    for record in records:
        kind = record.get("record_kind")
        if kind in ("stage_lock", "close_round", "support_audit", "block_event"):
            require(closed is None, "round already closed")
            keys(
                record,
                "record_kind record_id reviewer_id stage reason parent_record_sha256 event_at"
                + (" unsupported_slots" if kind == "support_audit" else "")
                + (" block_id" if kind == "block_event" else ""),
            )
            syn(record["record_id"])
            syn(record["reviewer_id"])
            utc(record["event_at"])
            require(record["record_id"] not in by_id, "record reused")
            if kind == "stage_lock":
                require(
                    record["reviewer_id"] in reviewers
                    and record["stage"] in ("MAIN_REPORT", "EXTRA_QA"),
                    "lock role/stage",
                )
                bids = [
                    b
                    for b, d in plan["decode"].items()
                    if d["reviewer_id"] == record["reviewer_id"] and d["stage"] == record["stage"]
                ]
                require(all(b in originals for b in bids), "cannot lock incomplete stage")
                locks.add((record["reviewer_id"], record["stage"]))
            elif kind == "support_audit":
                require(
                    all((r, st) in locks for r in reviewers for st in ("MAIN_REPORT", "EXTRA_QA")),
                    "content must lock before support audit",
                )
                require(
                    record["stage"] == "UNSUPPORTED_QA"
                    and record["reviewer_id"] in reviewers
                    and record["reason"] == "NA:not_supported:90",
                    "90-slot support audit",
                )
                require(
                    not any(
                        x.get("record_kind") == "support_audit"
                        and x["reviewer_id"] == record["reviewer_id"]
                        for x in by_id.values()
                    ),
                    "support audit reviewer repeated",
                )
                expected = {
                    f"SYN-slot-{r['qa_id']}-template"
                    for r in plan["virtual_registration"]
                    if r["stage"] == "EXTRA_QA"
                }
                require(
                    len(record["unsupported_slots"]) == len(expected) == 90,
                    "90 individual audit rows",
                )
                for audit in record["unsupported_slots"]:
                    keys(audit, "slot_id M E support_reason")
                    require(
                        audit["slot_id"] in expected, "unsupported audit duplicate/unknown slot"
                    )
                    expected.remove(audit["slot_id"])
                    string(audit["support_reason"])
                    for metric in ("M", "E"):
                        require(
                            audit[metric]
                            == {"status": "NA", "value": None, "na_reason": "not_supported"},
                            "unsupported metric status",
                        )
            elif kind == "close_round":
                string(record["reason"])
                require(closed is None, "already closed")
                closed = record
            else:
                require(
                    record["reviewer_id"] in reviewers
                    and record["reason"] in ("start", "pause", "resume", "complete"),
                    "block event",
                )
                block = record["block_id"]
                require(
                    any(
                        d["block_id"] == block
                        and d["reviewer_id"] == record["reviewer_id"]
                        and d["stage"] == record["stage"]
                        for d in plan["decode"].values()
                    ),
                    "unassigned block",
                )
                key = (record["reviewer_id"], block)
                prior = block_states.get(key)
                transition = record["reason"]
                allowed = {
                    "start": {None},
                    "pause": {"start", "resume"},
                    "resume": {"pause"},
                    "complete": {"start", "resume"},
                }
                require(
                    (prior["state"] if prior else None) in allowed[transition], "block transition"
                )
                require(
                    prior is None or utc(record["event_at"]) >= utc(prior["last_at"]), "block clock"
                )
                block_states[key] = {
                    "state": transition,
                    "last_at": record["event_at"],
                    "opened_at": prior["opened_at"] if prior else record["event_at"],
                    "pauses": list(prior["pauses"]) if prior else [],
                }
                if transition == "pause":
                    block_states[key]["pauses"].append({"start": record["event_at"], "end": None})
                elif transition == "resume":
                    block_states[key]["pauses"][-1]["end"] = record["event_at"]
                elif transition == "complete":
                    require(
                        all(
                            b in originals
                            for b, d in plan["decode"].items()
                            if d["reviewer_id"] == record["reviewer_id"] and d["block_id"] == block
                        ),
                        "block completion has pending items",
                    )
            by_id[record["record_id"]] = record
            continue
        bid = record.get("blind_id")
        assignment = plan["decode"].get(bid)
        require(assignment is not None, "unassigned blind item")
        require(closed is None, "round already closed")
        require(
            record["run_id"] == plan["run_id"] and record["block_id"] == assignment["block_id"],
            "assigned run/block",
        )
        slot = assignment["slot_id"]
        raw = raw_by_slot.get(slot)
        validate_score(record, root, raw, rules)
        require(
            all(record[k]["na_reason"] != "not_supported" for k in ("M", "E")),
            "unsupported is a separate post-content audit",
        )
        require(record["record_id"] not in by_id, "record reused")
        require(record["source_refs"] == source_pins[slot], "source pins changed")
        require(record["provenance"]["prev_event_sha256"] == previous, "score provenance chain")
        key = bid
        prev = latest.get(key)
        require(
            record["revision"] == (1 if prev is None else prev["revision"] + 1)
            and record["supersedes"] == (None if prev is None else prev["record_id"]),
            "revision chain",
        )
        if kind.startswith("independent"):
            require(
                record["reviewer_id"] == assignment["reviewer_id"]
                and record["provenance"]["role"] == "reviewer",
                "reviewer assignment",
            )
            if kind in ("independent_draft", "independent_submitted"):
                remaining = [
                    x["blind_id"]
                    for x in plan["public"][assignment["reviewer_id"]]
                    if x["blind_id"] not in originals
                ]
                require(remaining and bid == remaining[0], "planned reading order")
                block = block_states.get((assignment["reviewer_id"], assignment["block_id"]))
                require(
                    block
                    and block["state"] in ("start", "resume")
                    and utc(record["timing"]["opened_at"]) >= utc(block["opened_at"])
                    and utc(record["timing"]["submitted_at"]) >= utc(block["last_at"]),
                    "score timing outside active block",
                )
                opened, submitted = (
                    utc(record["timing"]["opened_at"]),
                    utc(record["timing"]["submitted_at"]),
                )
                overlaps = [
                    (max(opened, utc(p["start"])), min(submitted, utc(p["end"])))
                    for p in block["pauses"]
                    if p["end"] is not None
                    and utc(p["start"]) < submitted
                    and utc(p["end"]) > opened
                ]
                require(
                    [(utc(p["start"]), utc(p["end"])) for p in record["timing"]["pause_intervals"]]
                    == overlaps,
                    "score pauses differ from block events",
                )
            if assignment["stage"] == "EXTRA_QA":
                require(
                    (assignment["reviewer_id"], "MAIN_REPORT") in locks, "MAIN must lock before QA"
                )
            if kind == "independent_amendment":
                require(
                    bid in originals and record["provenance"]["amendment_reason"],
                    "amendment reason/original",
                )
                require(
                    record["provenance"]["parent_record_sha256"] == [digest(canonical(prev))],
                    "amendment parent",
                )
                require(slot not in decisions, "amendment after adjudication needs a new round")
                amended[bid] = record
            else:
                require(
                    bid not in originals
                    and (assignment["reviewer_id"], assignment["stage"]) not in locks,
                    "already locked",
                )
            if kind == "independent_submitted":
                require(
                    all(record[k]["status"] != "pending" for k in ("M", "E")),
                    "cannot submit pending",
                )
                originals[bid] = record
        else:
            require(
                kind in ("adjudicated", "consensus_link")
                and record["provenance"]["role"] == "adjudicator"
                and record["reviewer_id"] not in reviewers,
                "adjudicator role",
            )
            parents = [s for b, s in originals.items() if plan["decode"][b]["slot_id"] == slot]
            require(
                len(parents) == 2 and all((r, assignment["stage"]) in locks for r in reviewers),
                "two locked independent originals",
            )
            require(
                set(record["provenance"]["parent_record_sha256"])
                == {digest(canonical(p)) for p in parents},
                "decision parents",
            )
            require(record["provenance"]["decision_reason"], "decision reason")
            if kind == "consensus_link":
                current_parents = [amended.get(p["blind_id"], p) for p in parents]
                require(
                    judgments_equal(*parents)
                    and judgments_equal(parents[0], record)
                    and all(judgments_equal(p, record) for p in current_parents),
                    "not consensus",
                )
            require(slot not in decisions, "decision already exists")
            decisions[slot] = record
        latest[key] = record
        by_id[record["record_id"]] = record
        previous = digest(canonical(record))
    return {
        "originals": originals,
        "latest": latest,
        "amended": amended,
        "decisions": decisions,
        "locks": locks,
        "block_states": block_states,
        "closed": closed,
        "missing_content": len(all_supported - set(originals)),
        "support_audit_complete": sum(x.get("record_kind") == "support_audit" for x in records)
        == 2,
    }

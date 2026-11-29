"""Private SYN-only HMAC ordering, integer max-flow blocks, public opaque schedule."""

import hmac
import itertools
import math
from collections import Counter, deque

from . import ARMS, STAGES
from .core import canonical, integer, require, syn

# Deliberately public test key. This package cannot create or accept real evaluation keys.
SYN_KEY = b"SYN-RQ3-TEST-ONLY-20261116-NOT-A-REAL-SECRET\n"
LATIN = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def order_hash(reviewer, stage, purpose, item):
    return hmac.digest(
        SYN_KEY, canonical(["rq3-order-v1", 0, reviewer, stage, purpose, item]), "sha256"
    ).hex()


def ordered(items, reviewer, stage, purpose, key=str):
    return sorted(items, key=lambda x: (order_hash(reviewer, stage, purpose, key(x)), key(x)))


def blind(run, slot, reviewer, domain="blind"):
    return hmac.digest(
        SYN_KEY, canonical(["rq3-" + domain + "-v1", run, slot, reviewer]), "sha256"
    ).hex()


def assign_blocks(items, capacities):
    """Deterministic integral residual-network BFS. Input order is already HMAC sorted."""
    families = list(dict.fromkeys(x["family_id"] for x in items))
    counts = Counter(x["family_id"] for x in items)
    graph, residual = {}, {}

    def edge(u, v, cap):
        graph.setdefault(u, []).append(v)
        graph.setdefault(v, []).append(u)
        residual[u, v] = cap
        residual[v, u] = 0

    for f in families:
        edge("source", ("f", f), counts[f])
        for b in range(len(capacities)):
            edge(("f", f), ("b", b), 1)
    for b, cap in enumerate(capacities):
        integer(cap, 1)
        edge(("b", b), "sink", cap)
    flow = 0
    while True:
        parents, queue = {"source": None}, deque(["source"])
        while queue and "sink" not in parents:
            u = queue.popleft()
            for v in graph.get(u, []):
                if residual[u, v] and v not in parents:
                    parents[v] = u
                    queue.append(v)
        if "sink" not in parents:
            break
        v = "sink"
        while parents[v] is not None:
            u = parents[v]
            residual[u, v] -= 1
            residual[v, u] += 1
            v = u
        flow += 1
    missing = {f: residual["source", ("f", f)] for f in families if residual["source", ("f", f)]}
    require(
        flow == len(items),
        {
            "requested": len(items),
            "capacity": sum(capacities),
            "blocks": len(capacities),
            "unassigned_families": missing,
            "unassigned_items": [x["qa_id"] for x in items if x["family_id"] in missing],
        },
        "RQ3_ASSIGNMENT_INFEASIBLE",
    )
    result = [[] for _ in capacities]
    for f in families:
        available = [b for b in range(len(capacities)) if residual[("b", b), ("f", f)] == 1]
        for item, b in zip((x for x in items if x["family_id"] == f), available, strict=True):
            result[b].append(item)
    return result


def registry(questions, run):
    return [
        {
            "run_id": run,
            "qa_id": q["qa_id"],
            "arm": a,
            "slot_id": f"SYN-slot-{q['qa_id']}-{a}",
            "planned_first_attempt_id": f"SYN-first-{q['qa_id']}-{a}",
            "supported": q["support"][a]["supported"],
            "stage": STAGES[0 if q["task_type"] == "report" else 1],
            "plan_entry_id": f"SYN-plan-{q['qa_id']}-{a}",
        }
        for q in sorted(questions, key=lambda q: q["qa_id"])
        for a in ARMS
    ]


def make_plan(questions, reviewers, run, capacity=10, available_blocks=None):
    syn(run)
    integer(capacity, 1)
    require(len(reviewers) == 2 and len(set(reviewers)) == 2, "two distinct reviewers")
    for r in reviewers:
        syn(r)
    require(Counter(q["task_type"] for q in questions) == {"report": 60, "qa": 90}, "150 questions")
    require(len({q["qa_id"] for q in questions}) == 150, "duplicate question")
    available_blocks = {} if available_blocks is None else available_blocks
    require(type(available_blocks) is dict, "block availability map")
    regs = {(x["qa_id"], x["arm"]): x for x in registry(questions, run)}
    virtual, decode, blocks, public = [], {}, [], {}
    used_availability = set()
    for reviewer in reviewers:
        public[reviewer] = []
        labels = ordered(list(ARMS), reviewer, "ALL", "arm-labels")
        for stage, task in zip(STAGES, ("report", "qa"), strict=True):
            qs = ordered(
                [q for q in questions if q["task_type"] == task],
                reviewer,
                stage,
                "question-row",
                key=lambda q: q["qa_id"],
            )
            row_ids = ordered(range(4), reviewer, stage, "remaining-rows")
            rows = [
                row
                for row in row_ids
                for _ in range(15 if task == "report" else (23 if row in row_ids[:2] else 22))
            ]
            virtual_orders, actual = {}, {}
            for q, row in zip(qs, rows, strict=True):
                order = [labels[i] for i in LATIN[row]]
                virtual_orders[q["qa_id"]] = order
                virtual.append(
                    {"reviewer_id": reviewer, "qa_id": q["qa_id"], "stage": stage, "arms": order}
                )
                if task == "report":
                    actual[q["qa_id"]] = order
            if task == "qa":
                permutations = ordered(
                    list(itertools.permutations(ARMS[1:])), reviewer, stage, "actual-permutations"
                )
                for q, perm in zip(qs, [p for p in permutations for _ in range(15)], strict=True):
                    actual[q["qa_id"]] = list(perm)
            for wave in range(1, 5 if task == "report" else 4):
                items = ordered(qs, reviewer, stage, f"wave-{wave}", key=lambda q: q["qa_id"])
                minimum = max(
                    math.ceil(len(items) / capacity),
                    max(Counter(q["family_id"] for q in items).values()),
                )
                avail_key = f"{reviewer}/{stage}/{wave}"
                used_availability.add(avail_key)
                count = available_blocks.get(avail_key, minimum)
                integer(count, 0)
                assigned = assign_blocks(items, [capacity] * count)
                for b, members in enumerate(assigned):
                    block_id = blind(run, f"{stage}/{wave}/{b}", reviewer, "block")
                    blocks.append(
                        {
                            "reviewer_id": reviewer,
                            "stage": stage,
                            "wave": wave,
                            "block_id": block_id,
                            "planned_start_minute": len(blocks) * 75,
                            "planned_end_minute": len(blocks) * 75 + 60,
                            "capacity_items": capacity,
                            "planned_minutes": len(members) * 6,
                            "planned_items": len(members),
                        }
                    )
                    for q in ordered(
                        members, reviewer, stage, f"block-{wave}-{b}", key=lambda q: q["qa_id"]
                    ):
                        arm = actual[q["qa_id"]][wave - 1]
                        reg = regs[q["qa_id"], arm]
                        bid = blind(run, reg["slot_id"], reviewer)
                        require(bid not in decode, "blind ID collision")
                        decode[bid] = dict(
                            reg,
                            reviewer_id=reviewer,
                            blind_id=bid,
                            block_id=block_id,
                            family_id=q["family_id"],
                            registered_position=virtual_orders[q["qa_id"]].index(arm) + 1,
                            actual_position=wave,
                        )
                        public[reviewer].append(
                            {
                                "blind_id": bid,
                                "block_id": block_id,
                                "actual_order": len(public[reviewer]) + 1,
                                "neutral_id": blind(run, q["qa_id"], reviewer, "neutral"),
                            }
                        )
    require(set(available_blocks) <= used_availability, "unknown availability key")
    return {
        "schema_version": "nova508.rq3.plan/v0.1",
        "run_id": run,
        "capacity": capacity,
        "available_blocks": available_blocks,
        "virtual_registration": virtual,
        "decode": decode,
        "blocks": blocks,
        "public": public,
        "titles": {
            "virtual": "150 questions: virtual four-arm registration positions",
            "actual": "MAIN four-arm and QA three-arm actual reading positions",
        },
    }

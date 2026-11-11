"""Append-only reservation chains and the combined budget gate (D1 option A).

One process, two chains (``select`` = 072d, ``diag`` = 072c), one lock. A reservation
is persisted through the chain's ``writer`` *before* the caller may dispatch the paid
call. The combined accounted upper bound is

    legacy_upper + sum(chain upper)        (unknown outcomes keep the full reservation)

and a new reservation is refused when it would push that above ``stop`` (US$45) or
``ceiling`` (US$50). Option B (two runtimes) is supported only through
``option_b_allows`` which adds a margin for the other runtime's unseen reservations.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal

COST_KNOWN_STATUSES = frozenset({"judged", "labeled", "validation_failed", "incomplete"})
OVER_RESERVATION = "over_reservation_halt"


def enc(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode()


def sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def released_cost(outcome: dict, reserve: Decimal) -> Decimal | None:
    """Known observed cost, or None when the full reservation must be kept."""
    if outcome.get("status") not in COST_KNOWN_STATUSES or "observed_cost_upper_usd" not in outcome:
        return None
    cost = Decimal(str(outcome["observed_cost_upper_usd"]))
    check(Decimal(0) <= cost <= reserve, "Known usage exceeds reservation")
    return cost


@dataclass
class ChainState:
    upper: Decimal = Decimal(0)
    reserved: dict = field(default_factory=dict)
    outcomes: dict = field(default_factory=dict)

    @property
    def pending(self):
        return set(self.reserved) - set(self.outcomes)


def replay(events, *, chain: str, campaign: str, reserve: Decimal) -> ChainState:
    state, previous = ChainState(), None
    for number, event in enumerate(events, 1):
        body = {k: v for k, v in event.items() if k != "sha256"}
        check(event.get("sha256") == sha(enc(body)) and event.get("sequence") == number
              and event.get("previous_sha256") == previous and event.get("chain") == chain
              and event.get("campaign") == campaign, "Journal chain invalid")
        previous = event["sha256"]
        if event["kind"] == "reservation":
            digest = event["image_sha256"]
            check(digest not in state.reserved and Decimal(event["reserved_usd"]) == reserve,
                  "Duplicate identity or changed reservation")
            state.reserved[digest] = event
            state.upper += reserve
        elif event["kind"] == "result":
            digest = event["image_sha256"]
            check(digest in state.reserved and digest not in state.outcomes
                  and event["reservation_sha256"] == state.reserved[digest]["sha256"],
                  "Result has no unique reservation")
            state.outcomes[digest] = event
            if event["outcome"].get("status") == OVER_RESERVATION:
                # Provider reported more usage than reserved: account the full observed cost.
                cost = Decimal(str(event["outcome"]["observed_cost_upper_usd"]))
                check(cost > reserve, "Over-reservation status without excess cost")
                state.upper += cost - reserve
            else:
                cost = released_cost(event["outcome"], reserve)
                if cost is not None:
                    state.upper -= reserve - cost
    return state


class Chain:
    """``writer(name, body) -> receipt`` must create a *new* file and verify readback,
    raising on any failure. Nothing is appended in memory unless the writer returned."""

    def __init__(self, name: str, campaign: str, reserve: Decimal, writer, clock=None):
        self.name, self.campaign, self.reserve, self.writer = name, campaign, Decimal(reserve), writer
        self.events: list[dict] = []
        self.clock = clock or (lambda: datetime.now(UTC).isoformat())

    def state(self) -> ChainState:
        return replay(self.events, chain=self.name, campaign=self.campaign, reserve=self.reserve)

    def append(self, kind: str, **fields) -> dict:
        doc = {"schema": "nova508-vlm-ledger-v1", "chain": self.name, "campaign": self.campaign,
               "sequence": len(self.events) + 1,
               "previous_sha256": self.events[-1]["sha256"] if self.events else None,
               "time": self.clock(), "kind": kind, **fields}
        doc["sha256"] = sha(enc(doc))
        replay(self.events + [doc], chain=self.name, campaign=self.campaign, reserve=self.reserve)
        self.writer("ledger-%s-%06d-%s.json" % (self.name, doc["sequence"], doc["sha256"][:16]), enc(doc))
        self.events.append(doc)
        return doc


class Budget:
    def __init__(self, *, legacy_upper: Decimal, stop: Decimal, ceiling: Decimal, chains: dict):
        check(Decimal(stop) <= Decimal(ceiling), "Stop above ceiling")
        self.legacy_upper, self.stop, self.ceiling = Decimal(legacy_upper), Decimal(stop), Decimal(ceiling)
        self.chains = chains
        self.lock = threading.RLock()
        self.stopped = False

    def total_upper(self) -> Decimal:
        with self.lock:
            return self.legacy_upper + sum((c.state().upper for c in self.chains.values()), Decimal(0))

    def reserve(self, chain_name: str, image_sha256: str, **fields):
        """Persisted reservation document, or None when the combined stop is reached."""
        with self.lock:
            check(not self.stopped, "Budget already stopped")
            chain = self.chains[chain_name]
            check(image_sha256 not in chain.state().reserved, "Image already reserved in this chain")
            if self.total_upper() + chain.reserve > min(self.stop, self.ceiling):
                self.stopped = True
                return None
            return chain.append("reservation", image_sha256=image_sha256,
                                reserved_usd=str(chain.reserve), **fields)

    def settle(self, chain_name: str, reservation: dict, outcome: dict) -> dict:
        with self.lock:
            return self.chains[chain_name].append(
                "result", image_sha256=reservation["image_sha256"],
                reservation_sha256=reservation["sha256"], outcome=outcome)


def option_b_allows(*, seen_total: Decimal, own_reserve: Decimal, other_workers: int,
                    other_reserve: Decimal, stop: Decimal, listing_lag_slots: int = 1) -> bool:
    """Two-runtime fallback: assume every other worker holds one unseen reservation plus
    ``listing_lag_slots`` more for listing staleness."""
    margin = Decimal(other_workers + listing_lag_slots) * Decimal(other_reserve)
    return Decimal(seen_total) + Decimal(own_reserve) + margin <= Decimal(stop)

from decimal import Decimal

import pytest

from vlm.ledger import Budget, Chain, enc, option_b_allows, replay, sha

SEL, DIAG = Decimal("0.0098304"), Decimal("0.0122880")


class Store:
    def __init__(self, fail=False):
        self.files, self.fail = {}, fail

    def __call__(self, name, body):
        if self.fail:
            raise RuntimeError("write failed")
        assert name not in self.files
        self.files[name] = body
        return {"name": name}


def chains(store_sel=None, store_diag=None):
    return {"select": Chain("select", "072d", SEL, store_sel or Store()),
            "diag": Chain("diag", "072c", DIAG, store_diag or Store())}


def judged(cost):
    return {"status": "judged", "observed_cost_upper_usd": str(cost)}


def test_reservation_is_persisted_before_returning():
    store = Store()
    c = chains(store)
    budget = Budget(legacy_upper=Decimal("12.0885831"), stop=Decimal(45), ceiling=Decimal(50), chains=c)
    doc = budget.reserve("select", "a" * 64, image_key="k")
    assert any(doc["sha256"][:16] in name for name in store.files)
    assert budget.total_upper() == Decimal("12.0885831") + SEL


def test_failed_write_leaves_no_reservation():
    c = chains(Store(fail=True))
    budget = Budget(legacy_upper=Decimal(0), stop=Decimal(45), ceiling=Decimal(50), chains=c)
    with pytest.raises(RuntimeError):
        budget.reserve("select", "a" * 64)
    assert c["select"].events == [] and budget.total_upper() == 0


def test_known_cost_releases_and_unknown_keeps_full_reservation():
    c = chains()
    budget = Budget(legacy_upper=Decimal(0), stop=Decimal(45), ceiling=Decimal(50), chains=c)
    r1 = budget.reserve("select", "a" * 64)
    budget.settle("select", r1, judged("0.003"))
    r2 = budget.reserve("diag", "a" * 64)  # same image, other chain: allowed
    budget.settle("diag", r2, {"status": "uncertain_no_retry"})
    r3 = budget.reserve("diag", "b" * 64)
    budget.settle("diag", r3, {"status": "validation_failed", "observed_cost_upper_usd": "0.004"})
    assert budget.total_upper() == Decimal("0.003") + DIAG + Decimal("0.004")


def test_combined_stop_at_45_stops_both_chains():
    c = chains()
    budget = Budget(legacy_upper=Decimal(45) - SEL - DIAG / 2, stop=Decimal(45), ceiling=Decimal(50), chains=c)
    assert budget.reserve("select", "a" * 64) is not None
    assert budget.reserve("diag", "b" * 64) is None
    with pytest.raises(RuntimeError):
        budget.reserve("select", "c" * 64)
    assert budget.total_upper() <= Decimal(45)


def test_duplicate_in_same_chain_and_cost_above_reservation_rejected():
    c = chains()
    budget = Budget(legacy_upper=Decimal(0), stop=Decimal(45), ceiling=Decimal(50), chains=c)
    r = budget.reserve("select", "a" * 64)
    with pytest.raises(RuntimeError):
        budget.reserve("select", "a" * 64)
    with pytest.raises(RuntimeError):
        budget.settle("select", r, judged("0.02"))
    assert len(c["select"].events) == 1


def test_tampered_chain_detected_on_replay():
    c = chains()
    budget = Budget(legacy_upper=Decimal(0), stop=Decimal(45), ceiling=Decimal(50), chains=c)
    budget.reserve("select", "a" * 64)
    events = [dict(e) for e in c["select"].events]
    events[0]["image_sha256"] = "b" * 64
    with pytest.raises(RuntimeError):
        replay(events, chain="select", campaign="072d", reserve=SEL)
    body = {k: v for k, v in c["select"].events[0].items() if k != "sha256"}
    assert c["select"].events[0]["sha256"] == sha(enc(body))


def test_option_b_margin():
    assert option_b_allows(seen_total=Decimal("44.9"), own_reserve=SEL, other_workers=2,
                           other_reserve=DIAG, stop=Decimal(45))
    assert not option_b_allows(seen_total=Decimal("44.97"), own_reserve=SEL, other_workers=2,
                               other_reserve=DIAG, stop=Decimal(45))

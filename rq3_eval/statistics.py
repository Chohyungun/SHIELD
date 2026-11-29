"""Prespecified paired estimands, shared family draws, ICC(A,1), linear kappa."""

from collections import Counter
from itertools import combinations

import numpy as np

from . import ARMS
from .core import digest, require


def result(value=None, reason=None):
    return {"value": value, "reason": reason}


def quantile(values, p):
    if not len(values):
        return None
    x = np.sort(np.asarray(values, dtype=float))
    h = (len(x) - 1) * p
    j = int(np.floor(h))
    f = h - j
    return float((1 - f) * x[j] + f * x[min(j + 1, len(x) - 1)])


def summary(values):
    return {
        "n": len(values),
        "mean": float(np.mean(values)) if len(values) else None,
        "median": quantile(values, 0.5),
        "q1": quantile(values, 0.25),
        "q3": quantile(values, 0.75),
        "p95": quantile(values, 0.95),
        "min": float(min(values)) if len(values) else None,
        "max": float(max(values)) if len(values) else None,
    }


class FamilyDraws:
    def __init__(self, families):
        self.families = sorted(set(families))
        f = len(self.families)
        self.draws = (
            np.random.Generator(np.random.PCG64(0)).integers(0, f, size=(10000, f), dtype=np.int64)
            if f
            else np.zeros((10000, 0), dtype=np.int64)
        )
        # Portable hash: contiguous row-major signed little-endian int64, no header.
        self.sha256 = digest(self.draws.astype("<i8").tobytes(order="C"))
        self.weights = np.zeros((10000, f), dtype=np.int64)
        if f:
            np.add.at(self.weights, (np.arange(10000)[:, None], self.draws), 1)

    def metadata(self):
        return {
            "families": self.families,
            "seed": 0,
            "reps": 10000,
            "generator": "PCG64",
            "dtype": "little_endian_int64_row_major",
            "draw_sha256": self.sha256,
            "numpy_version": np.__version__,
        }

    def ci(self, samples, contributing, empty_reason="no_pairs"):
        valid = np.isfinite(samples)
        n = int(valid.sum())
        reason = (
            empty_reason
            if contributing == 0
            else "insufficient_independent_families"
            if contributing < 2
            else "insufficient_valid_resamples"
            if n < 2
            else None
        )
        return {
            "value": None
            if reason
            else [quantile(samples[valid], 0.025), quantile(samples[valid], 0.975)],
            "reason": reason,
            "valid_resamples": n,
            "invalid_resamples": 10000 - n,
            "invalid_reasons": {} if n == 10000 else {"not_estimable": 10000 - n},
            "conditional_on_estimable_draws": n != 10000,
            "coverage": "individual_unadjusted_95_percent_family_resampling",
        }


def _divide(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def paired(rows, arm_a, arm_b, metric, draws):
    losses, valid = Counter(), []
    for row in rows:
        values = [
            row["scores"].get(a, {}).get(metric, {"status": "pending", "value": None})
            for a in (arm_a, arm_b)
        ]
        if all(v["status"] == "scored" for v in values):
            a, b = [v["value"] for v in values]
            difference = a - b if metric == "M" else int(a > b) - int(a < b)
            valid.append((row["family_id"], difference, a, b))
        else:
            states = [v["status"] for v in values]
            loss = (
                "both_NA" if states == ["NA", "NA"] else "one_NA" if "NA" in states else "pending"
            )
            losses[loss] += 1
            for v in values:
                if v["status"] == "NA":
                    losses["NA:" + v["na_reason"]] += 1
    counts = np.array([sum(f == fam for f, *_ in valid) for fam in draws.families])
    sums = np.array([sum(d for f, d, *_ in valid if f == fam) for fam in draws.families])
    family_means = _divide(sums, counts)
    boot = _divide(draws.weights @ sums, draws.weights @ counts)
    famboot = _divide(draws.weights @ np.nan_to_num(family_means), draws.weights @ (counts > 0))
    ds = [d for _, d, *_ in valid]
    n = len(ds)
    f = int((counts > 0).sum())
    out = {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "metric": metric,
        "n_scope": len(rows),
        "n_pairs": n,
        "contributing_families": f,
        "pair_losses": dict(losses),
        "estimate": result(float(np.mean(ds)) if n else None, None if n else "no_pairs"),
        "median_difference": quantile(ds, 0.5) if metric == "M" else None,
        "ci": draws.ci(boot, f),
        "family_equal_weight": result(
            float(np.nanmean(family_means)) if f else None, None if f else "no_pairs"
        ),
        "family_equal_weight_ci": draws.ci(famboot, f),
    }
    if metric == "E":
        out["higher_equal_lower"] = {
            name: {
                "n": sum(d == v for d in ds),
                "proportion": sum(d == v for d in ds) / n if n else None,
            }
            for name, v in [("higher", 1), ("equal", 0), ("lower", -1)]
        }
    return out


def icc(x, weights=None):
    """Returns a vector for draw-by-observation weights, or a single nullable result."""
    x = np.asarray(x, dtype=float).reshape(-1, 2)
    scalar = weights is None
    w = np.ones((1, len(x))) if scalar else np.asarray(weights, dtype=float)
    n = w.sum(axis=1)
    means = x.mean(axis=1)
    grand = _divide(w @ x.sum(axis=1), 2 * n)
    colmeans = _divide(w @ x, n[:, None])
    total = w @ (x * x).sum(axis=1) - 2 * n * grand**2
    ssitem = 2 * (w @ (means**2) - n * grand**2)
    ssrater = n * ((colmeans - grand[:, None]) ** 2).sum(axis=1)
    sserror = np.maximum(total - ssitem - ssrater, 0)  # remove cancellation only in sum of squares
    mi = _divide(ssitem, n - 1)
    mr = ssrater
    me = _divide(sserror, n - 1)
    denominator = mi + me + _divide(2 * (mr - me), n)
    value = _divide(mi - me, denominator)
    value[(n < 2) | (total <= 0) | ~np.isfinite(denominator)] = np.nan
    if not scalar:
        return value
    reason = (
        "insufficient_pairs"
        if n[0] < 2
        else "zero_variance"
        if total[0] <= 0
        else "zero_or_nonfinite_denominator"
        if not np.isfinite(value[0])
        else None
    )
    return result(None if reason else float(value[0]), reason)


def kappa(x, weights=None):
    x = np.asarray(x, dtype=int).reshape(-1, 2)
    require(not len(x) or np.all((x >= 0) & (x <= 3)), "E categories")
    scalar = weights is None
    w = np.ones((1, len(x))) if scalar else np.asarray(weights, dtype=float)
    matrix = np.zeros((len(w), 4, 4))
    for a in range(4):
        for b in range(4):
            matrix[:, a, b] = w @ ((x[:, 0] == a) & (x[:, 1] == b))
    n = w.sum(axis=1)
    linear = 1 - np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]) / 3
    po = _divide((matrix * linear).sum(axis=(1, 2)), n)
    marg = matrix.sum(axis=2)[:, :, None] * matrix.sum(axis=1)[:, None, :]
    pe = _divide((marg * linear).sum(axis=(1, 2)), n * n)
    value = _divide(po - pe, 1 - pe)
    if not scalar:
        return value
    reason = (
        "no_pairs"
        if not len(x)
        else "zero_expected_disagreement"
        if not np.isfinite(value[0])
        else None
    )
    return dict(
        **result(None if reason else float(value[0]), reason),
        confusion=matrix[0].astype(int).tolist(),
    )


def agreement(rows, arm, metric, reviewer_pair, draws):
    valid, losses = [], Counter()
    for row in rows:
        vals = [
            row.get("independent", {})
            .get(r, {})
            .get(arm, {})
            .get(metric, {"status": "pending", "value": None})
            for r in reviewer_pair
        ]
        if all(v["status"] == "scored" for v in vals):
            valid.append((row["family_id"], vals[0]["value"], vals[1]["value"]))
        else:
            state = [v["status"] for v in vals]
            losses[
                "both_NA" if state == ["NA", "NA"] else "one_NA" if "NA" in state else "pending"
            ] += 1
            if state == ["NA", "NA"] and vals[0]["na_reason"] != vals[1]["na_reason"]:
                losses["NA_reason_mismatch"] += 1
    x = np.array([[a, b] for _, a, b in valid], dtype=float).reshape(-1, 2)
    family_indices = [draws.families.index(f) for f, _, _ in valid]
    weights = draws.weights[:, family_indices]
    contributing = len(set(family_indices))
    n = len(x)
    equal = x[:, 0] == x[:, 1]
    f = icc if metric == "M" else kappa
    coefficient = f(x)
    bootstrap = f(x, weights)
    out = {
        "arm": arm,
        "metric": metric,
        "reviewer_pair": list(reviewer_pair),
        "n_pairs": n,
        "losses": dict(losses),
        "coefficient": coefficient,
        "ci": draws.ci(bootstrap, contributing),
        "exact_match": result(float(equal.mean()) if n else None, None if n else "no_pairs"),
        "exact_match_ci": draws.ci(_divide(weights @ equal, weights.sum(axis=1)), contributing),
    }
    if metric == "M":
        delta = x[:, 0] - x[:, 1]
        out.update(
            signed_difference=summary(delta),
            absolute_difference=summary(abs(delta)),
            absolute_difference_mean_ci=draws.ci(
                _divide(weights @ abs(delta), weights.sum(axis=1)), contributing
            ),
        )

        # Integer multiplicities recreate every sampled observation before type-7 quantiles.
        def weighted_quantiles(values, p):
            if not len(values):
                return np.full(10000, np.nan)
            order = np.argsort(values, kind="stable")
            sorted_values = values[order]
            cumulative = np.cumsum(weights[:, order], axis=1)
            totals = cumulative[:, -1]
            h = (totals - 1) * p
            lo = np.floor(h)
            index_lo = (cumulative <= lo[:, None]).sum(axis=1).clip(0, len(values) - 1)
            index_hi = (cumulative <= (lo + 1)[:, None]).sum(axis=1).clip(0, len(values) - 1)
            sampled = sorted_values[index_lo] * (1 - (h - lo)) + sorted_values[index_hi] * (h - lo)
            sampled[totals == 0] = np.nan
            return sampled

        for name, values in [("signed_difference", delta), ("absolute_difference", abs(delta))]:
            out[name + "_quantile_ci"] = {
                label: draws.ci(weighted_quantiles(values, p), contributing)
                for label, p in [("median", 0.5), ("q1", 0.25), ("q3", 0.75)]
            }
    return out


def validate_exclusions(exclusions, questions, root):
    from .core import keys, read_ref, syn

    excluded, reasons = set(), {}
    ids = {q["qa_id"] for q in questions}
    families = {q["family_id"] for q in questions}
    for x in exclusions:
        keys(x, "decision_id target_kind target_id reason blinded decision_ref")
        syn(x["decision_id"])
        require(
            x["blinded"] is True and x["reason"] in ("blind_input_error", "source_leakage"),
            "invalid exclusion reason",
        )
        require(x["target_kind"] in ("question", "family"), "exclusion target")
        require(
            x["target_id"] in (ids if x["target_kind"] == "question" else families),
            "unknown exclusion target",
        )
        read_ref(root, x["decision_ref"])
        for q in questions:
            if q["qa_id" if x["target_kind"] == "question" else "family_id"] == x["target_id"]:
                excluded.add(q["qa_id"])
                reasons[q["qa_id"]] = x["reason"]
    return excluded, reasons


def comparison_tables(rows, excluded=(), provisional=True):
    require(
        len({(r["qa_id"], r["stratum"]) for r in rows}) == len(rows), "duplicate question/stratum"
    )
    tables = []
    for stratum in sorted({r["stratum"] for r in rows}):
        for scope, arms in [
            ("MAIN_REPORT", ARMS),
            ("ALL_GENERATIVE", ARMS[1:]),
            ("EXTRA_QA", ARMS[1:]),
        ]:
            planned = [
                r
                for r in rows
                if r["stratum"] == stratum and (scope == "ALL_GENERATIVE" or r["stage"] == scope)
            ]
            subset = [r for r in planned if r["qa_id"] not in excluded]
            draws = FamilyDraws(r["family_id"] for r in subset)
            comps = [
                paired(subset, a, b, m, draws) for a, b in combinations(arms, 2) for m in ("M", "E")
            ]
            rpairs = sorted({tuple(r["reviewer_pair"]) for r in subset})
            agreements, sensitivities, amended = [], [], []
            for pair in rpairs:
                pairrows = [r for r in subset if tuple(r["reviewer_pair"]) == pair]
                agreements.extend(
                    agreement(pairrows, a, m, pair, draws) for a in arms for m in ("M", "E")
                )
                if scope == "MAIN_REPORT":
                    pooled = [
                        dict(
                            r,
                            independent={
                                reviewer: {
                                    "POOLED": r.get("independent", {}).get(reviewer, {}).get(a, {})
                                }
                                for reviewer in pair
                            },
                        )
                        for r in pairrows
                        for a in arms
                    ]
                    for metric in ("M", "E"):
                        pooled_agreement = agreement(pooled, "POOLED", metric, pair, draws)
                        pooled_agreement["interpretation"] = "descriptive_only_mixed_arm_variance"
                        agreements.append(pooled_agreement)
                # Original values, kept separate by reviewer pair (including replacement rounds).
                for reviewer in pair:
                    original = [
                        dict(r, scores=r.get("independent", {}).get(reviewer, {})) for r in pairrows
                    ]
                    sensitivities.append(
                        {
                            "reviewer_id": reviewer,
                            "reviewer_pair": list(pair),
                            "comparisons": [
                                paired(original, a, b, m, draws)
                                for a, b in combinations(arms, 2)
                                for m in ("M", "E")
                            ],
                        }
                    )
                    if any("amended_independent" in r for r in pairrows):
                        amended_rows = [
                            dict(r, scores=r.get("amended_independent", {}).get(reviewer, {}))
                            for r in pairrows
                        ]
                        amended.append(
                            {
                                "reviewer_id": reviewer,
                                "reviewer_pair": list(pair),
                                "comparisons": [
                                    paired(amended_rows, a, b, m, draws)
                                    for a, b in combinations(arms, 2)
                                    for m in ("M", "E")
                                ],
                            }
                        )
            armstats = {}
            for arm in arms:
                mvalues = [
                    r["scores"][arm]["M"]["value"]
                    for r in subset
                    if r["scores"].get(arm, {}).get("M", {}).get("status") == "scored"
                ]
                evalues = [
                    r["scores"][arm]["E"]["value"]
                    for r in subset
                    if r["scores"].get(arm, {}).get("E", {}).get("status") == "scored"
                ]
                armstats[arm] = {
                    "M": summary(mvalues),
                    "E_distribution": {str(v): evalues.count(v) for v in range(4)},
                    "category_counts": dict(
                        sum(
                            (
                                Counter(r["scores"].get(arm, {}).get("category_counts", {}))
                                for r in subset
                            ),
                            Counter(),
                        )
                    ),
                }
            tables.append(
                {
                    "title": f"{scope} / {stratum} / "
                    + ("provisional" if provisional else "closed"),
                    "scope": scope,
                    "stratum": stratum,
                    "planned_questions": len(planned),
                    "analyzed_questions": len(subset),
                    "excluded_questions": len(planned) - len(subset),
                    "provisional": provisional,
                    "draws": draws.metadata(),
                    "comparisons": comps,
                    "agreement": agreements,
                    "original_reviewer_sensitivity": sensitivities,
                    "amended_reviewer_sensitivity": amended,
                    "arm_statistics": armstats,
                }
            )
    return tables


def workload():
    return {"main_person_hours": str(48 + 3.2 + 12), "full_person_hours": str(102 + 3 + 6.8 + 12)}

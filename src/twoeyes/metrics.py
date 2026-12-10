"""Scores, information estimates and synergy, with confidence intervals by resampling tasks.

Information. For a condition X with predictions p_i of binary outcomes z_i,

    I_X = mean_i [ CE(z_i, b_k(i)) - CE(z_i, p_i) ]          (bits per question)

where CE is the cross-entropy (log loss) in bits and b_k is the base rate of the question's kind
(co-change or tests) over the evaluated set. I_X is how much better than the base rate X predicts.
It estimates the *usable* information that X's view gives about Z under the agent's computation
(V-information), a lower bound on the Shannon information I(Z; view). It can be negative.

Synergy, following the experiment's decomposition, and the two comparisons that separate
interaction from mere combination:

    S_team    = I_{A+B} - I_A - I_B     interaction synergy (positive: more than the sum)
    S_single  = I_{AB}  - I_A - I_B     the same for one agent holding both views
    D_int     = I_{A+B} - I_{AB}        what interaction adds over one agent with both views
    D_pool    = I_{A+B} - I_pool        what interaction adds over averaging independent answers

Questions within a task are correlated, so intervals come from resampling whole tasks.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict

EPS = 0.01  # probabilities are clipped to [EPS, 1 - EPS] for the log loss (fixed before any run)


def _clip(p: float) -> float:
    return min(max(p, EPS), 1 - EPS)


def logloss(p: float, z: int) -> float:
    p = _clip(p)
    return -math.log2(p if z else 1 - p)


def brier(p: float, z: int) -> float:
    return (p - z) ** 2


def base_rates(rows: list[dict]) -> dict[str, float]:
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r["outcome"])
    return {k: sum(v) / len(v) for k, v in by_kind.items()}


def score(rows: list[dict], preds: dict[str, float]) -> dict:
    """rows: [{qid, task_id, kind, outcome}]; preds: qid -> probability."""
    rates = base_rates(rows)
    n = len(rows)
    if n == 0:
        return {"n": 0}
    acc = sum((preds[r["qid"]] > 0.5) == bool(r["outcome"]) for r in rows) / n
    bs = sum(brier(preds[r["qid"]], r["outcome"]) for r in rows) / n
    ll = sum(logloss(preds[r["qid"]], r["outcome"]) for r in rows) / n
    gain = sum(logloss(rates[r["kind"]], r["outcome"]) - logloss(preds[r["qid"]], r["outcome"]) for r in rows) / n
    return {"n": n, "accuracy": acc, "brier": bs, "logloss_bits": ll, "info_bits": gain}


def derived(scores: dict[str, dict]) -> dict[str, float]:
    I = {c: s["info_bits"] for c, s in scores.items() if s.get("n")}
    out = {}
    if {"A", "B", "A+B"} <= I.keys():
        out["S_team"] = I["A+B"] - I["A"] - I["B"]
    if {"A", "B", "AB"} <= I.keys():
        out["S_single"] = I["AB"] - I["A"] - I["B"]
    if {"A+B", "AB"} <= I.keys():
        out["D_int"] = I["A+B"] - I["AB"]
    if {"A+B", "pool"} <= I.keys():
        out["D_pool"] = I["A+B"] - I["pool"]
    if {"pool", "A", "B"} <= I.keys():
        out["S_pool"] = I["pool"] - I["A"] - I["B"]
    return out


def complementarity(rows: list[dict], a: dict[str, float], b: dict[str, float]) -> dict:
    """How the two independent agents' errors overlap."""
    n = len(rows)
    right = lambda p, z: (p > 0.5) == bool(z)
    both = sum(right(a[r["qid"]], r["outcome"]) and right(b[r["qid"]], r["outcome"]) for r in rows)
    only_a = sum(right(a[r["qid"]], r["outcome"]) and not right(b[r["qid"]], r["outcome"]) for r in rows)
    only_b = sum(not right(a[r["qid"]], r["outcome"]) and right(b[r["qid"]], r["outcome"]) for r in rows)
    la = [math.log(_clip(a[r["qid"]]) / (1 - _clip(a[r["qid"]]))) for r in rows]
    lb = [math.log(_clip(b[r["qid"]]) / (1 - _clip(b[r["qid"]]))) for r in rows]
    return {"both_right": both / n, "only_A_right": only_a / n, "only_B_right": only_b / n,
            "neither_right": (n - both - only_a - only_b) / n, "logit_correlation": _corr(la, lb)}


def _corr(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((v - mx) ** 2 for v in x))
    sy = math.sqrt(sum((v - my) ** 2 for v in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


def bootstrap(rows: list[dict], preds: dict[str, dict[str, float]], n_boot: int = 2000, seed: int = 0) -> dict:
    """95% percentile intervals for every score and derived quantity, resampling tasks."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    tasks = sorted(by_task)
    rng = random.Random(seed)
    samples = defaultdict(list)
    for _ in range(n_boot):
        sample = []
        for i, t in enumerate(rng.choices(tasks, k=len(tasks))):
            sample += [dict(r, task_id=f"{t}#{i}") for r in by_task[t]]
        sc = {c: score(sample, p) for c, p in preds.items()}
        for c, s in sc.items():
            for k in ("accuracy", "brier", "logloss_bits", "info_bits"):
                samples[f"{c}.{k}"].append(s[k])
        for k, v in derived(sc).items():
            samples[k].append(v)
    ci = {}
    for k, v in samples.items():
        v.sort()
        ci[k] = (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1])
    return ci

"""Bag-level decisions: is there a threat in this bag? And: do two views beat one?

DvXray photographs every bag from two sides and has real clean bags, so here we can
measure what a checkpoint cares about: threats caught and clean bags stopped.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .loader import load_index
from .taxonomy import ANNOTATED, THREATS


def auc(y, s):
    order = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1
    # average ranks for ties
    s = np.asarray(s, float)
    u, inv = np.unique(s, return_inverse=True)
    rank = np.zeros(len(u))
    np.add.at(rank, inv, order)
    rank = rank / np.bincount(inv)
    y = np.asarray(y, bool)
    return float((rank[inv][y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def alarms_at(y, s, recall):
    y = np.asarray(y, bool)
    thr = np.quantile(s[y], 1 - recall, method="lower")
    return float((s[~y] >= thr).mean()), float(thr)


def threat_scores(rows, preds):
    """Per picture: the best score for each threat class."""
    out = np.zeros((len(rows), len(THREATS)))
    for i, (r, p) in enumerate(zip(rows, preds)):
        for l, s in zip(p["labels"], p["scores"]):
            if l in THREATS and l in ANNOTATED[r["source"]]:
                j = THREATS.index(l)
                out[i, j] = max(out[i, j], s)
    return out


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def pairs(rows, preds, split_rows=None):
    s, views = threat_scores(rows, preds), defaultdict(dict)
    for i, r in enumerate(rows):
        if r["source"] == "dvxray":
            views[r["group"]]["OL" if "_OL" in r["name"] else "SD"] = i
    keep = [(v["OL"], v["SD"]) for v in views.values() if len(v) == 2]
    a, b = np.array(keep).T
    y = np.array([any(o["label"] in THREATS for k in (i, j) for o in rows[k]["objects"]) for i, j in keep])
    return s[a], s[b], y


def features(a, b):
    """What the fusion sees: best single view, and how well the two views agree on the same item."""
    both = np.sqrt(a * b).max(1)
    return np.stack([logit(np.maximum(a.max(1), b.max(1))), logit(both), np.ones(len(a))], 1)


def fit_fusion(a, b, y):
    X = features(a, b)
    f = lambda w: np.mean(np.logaddexp(0, -(2 * y - 1) * (X @ w))) + 1e-3 * (w[:2] ** 2).sum()
    return minimize(f, np.zeros(3), method="BFGS").x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--suffix", default="", help="_flips for the second look")
    ap.add_argument("--out", default="results/bags.json")
    a = ap.parse_args()
    R = {s: load_index(split=s) for s in ("val", "test")}
    P = {s: json.loads((Path(a.run) / f"pred_{s}{a.suffix}.json").read_text()) for s in R}
    va, vb, vy = pairs(R["val"], P["val"])
    ta, tb, ty = pairs(R["test"], P["test"])
    w = fit_fusion(va, vb, vy)                                 # learned on val, scored on test
    methods = {"first view only": ta.max(1), "second view only": tb.max(1), "either view (max)": np.maximum(ta.max(1), tb.max(1)),
               "two-view fusion": features(ta, tb) @ w}
    rep = {"test_bags": len(ty), "with_threat": int(ty.sum()), "clean": int((~ty).sum()), "fusion_weights": w.round(4).tolist(), "methods": {}}
    for k, s in methods.items():
        rep["methods"][k] = {"auc": round(auc(ty, s), 4), **{f"clean_bags_stopped_at_{int(r * 100)}": round(alarms_at(ty, s, r)[0], 4) for r in (0.95, 0.9, 0.8)}}
    rng, d = np.random.default_rng(0), []
    one, two = methods["either view (max)"], methods["two-view fusion"]
    for _ in range(1000):
        i = rng.integers(0, len(ty), len(ty))
        d.append(auc(ty[i], two[i]) - auc(ty[i], one[i]))
    rep["fusion_minus_max_auc_ci95"] = np.quantile(d, [0.025, 0.975]).round(4).tolist()
    d = []
    avg = (alarms_at(ty, ta.max(1), 0.9)[0] + alarms_at(ty, tb.max(1), 0.9)[0]) / 2
    rep["clean_bags_stopped_at_90_change_vs_one_view"] = round(alarms_at(ty, two, 0.9)[0] / avg - 1, 4)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

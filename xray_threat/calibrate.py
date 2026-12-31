"""Honest scores and the clear, review, alarm limits for the main detector. Learned on val, measured on test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .metrics import expected_calibration_error, iou_matrix
from .taxonomy import ANNOTATED, CLASSES, SOURCES, THREATS

EPS = 1e-5


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def nll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def known_classes(row):
    """Classes that we can check on this bag. A clean bag holds no threat at all, so there every threat box is wrong."""
    return set(ANNOTATED[row["source"]]) | (set(THREATS) if not row["objects"] else set())


def table(rows, preds, min_score=0.01):
    """One row per box of a class that this scanner's dataset labels: score, class, correct or not."""
    s, l, y = [], [], []
    for r, p in zip(rows, preds):
        known = known_classes(r)
        gt = [(o["label"], o["box"]) for o in r["objects"]]
        iou = iou_matrix(p["boxes"], [b for _, b in gt]) if gt and p["boxes"] else None
        used = set()
        for k, (lab, sc) in enumerate(zip(p["labels"], p["scores"])):       # already sorted by score
            if sc < min_score or lab not in known:
                continue
            hit = [g for g in range(len(gt)) if gt[g][0] == lab and g not in used and iou[k, g] >= 0.5] if iou is not None else []
            if hit:
                used.add(max(hit, key=lambda g: iou[k, g]))
            s.append(sc)
            l.append(lab)
            y.append(bool(hit))
    return np.array(s), np.array(l), np.array(y, float)


def fit(s, l, y):
    """p = sigmoid(a * logit(score) + b), one (a, b) per class, pulled towards the shared fit."""
    z = logit(s)
    g = minimize(lambda w: nll(sigmoid(w[0] * z + w[1]), y), [1.0, 0.0], method="Nelder-Mead").x
    out = {}
    for c in CLASSES:
        m = l == c
        f = lambda w: (nll(sigmoid(w[0] * z[m] + w[1]), y[m]) if m.sum() > 20 else 0) + 0.02 * np.sum((w - g) ** 2)
        out[c] = minimize(f, g, method="Nelder-Mead").x.round(5).tolist()
    return out


def apply(cal, s, l):
    if len(s) == 0:
        return np.zeros(0)
    ab = np.array([cal[c] for c in l])
    return sigmoid(ab[:, 0] * logit(s) + ab[:, 1])


def bag_view(rows, preds, cal):
    """Per picture: best calibrated threat score (this decides, as in the live system), and best score on a real threat."""
    top, on = np.zeros(len(rows)), np.full(len(rows), np.nan)
    for i, (r, p) in enumerate(zip(rows, preds)):
        k = [j for j, l in enumerate(p["labels"]) if l in THREATS]
        q = apply(cal, [p["scores"][j] for j in k], [p["labels"][j] for j in k])
        top[i] = q.max() if len(q) else 0
        real = [o["box"] for o in r["objects"] if o["label"] in THREATS]
        if real:
            on[i] = 0
            if k:                                              # any threat label counts, the box must be on the real item
                hit = iou_matrix([p["boxes"][j] for j in k], real).max(1) >= 0.5
                on[i] = q[hit].max() if hit.any() else 0
    return top, on


def main():
    from .loader import load_index       # needs PyTorch, the functions above do not

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--suffix", default="_flips")
    ap.add_argument("--clear-recall", type=float, default=0.98, help="share of bags with a threat that must not be cleared (val)")
    ap.add_argument("--alarm-false", type=float, default=0.02, help="share of clean bags that may alarm (val)")
    ap.add_argument("--detector", required=True, help="ONNX file name for the service")
    ap.add_argument("--save", default="models/inspector.json")
    ap.add_argument("--out", default="results/triage.json")
    a = ap.parse_args()
    R = {s: load_index(split=s) for s in ("val", "test")}
    P = {s: json.loads((Path(a.run) / f"pred_{s}{a.suffix}.json").read_text()) for s in R}
    sv, st = table(R["val"], P["val"]), table(R["test"], P["test"])
    cal = fit(*sv)
    q = apply(cal, st[0], st[1])
    rep = {"calibration_error": {"raw": round(expected_calibration_error(st[0], st[2]), 4), "calibrated": round(expected_calibration_error(q, st[2]), 4)}}
    top, on = bag_view(R["val"], P["val"], cal)
    has, clean = ~np.isnan(on), np.array([not r["objects"] for r in R["val"]])
    low = float(np.quantile(top[has], 1 - a.clear_recall, method="lower"))
    high = max(low, float(np.quantile(top[clean], 1 - a.alarm_false, method="higher")) + 1e-6)
    top, on = bag_view(R["test"], P["test"], cal)
    has, clean = ~np.isnan(on), np.array([not r["objects"] for r in R["test"]])
    src = np.array([r["source"] for r in R["test"]])
    share = lambda x: {"clear": round(float((x < low).mean()), 4), "review": round(float(((x >= low) & (x < high)).mean()), 4),
                       "alarm": round(float((x >= high).mean()), 4), "bags": int(len(x))}
    rep |= {"low": low, "high": high, "clear_recall_target": a.clear_recall, "bags_with_threat": share(top[has]),
            "real_item_marked": round(float((on[has] >= low).mean()), 4), "clean_bags": share(top[clean]),
            "bags_with_threat_by_scanner": {s: share(top[has & (src == s)]) for s in SOURCES if (has & (src == s)).sum() > 20}}
    Path(a.save).write_text(json.dumps({"detector": a.detector, "segmenter": "segmenter.onnx", "drift": "drift.json", "classes": CLASSES,
                                        "threats": THREATS, "calibration": cal, "low": low, "high": high}, indent=1))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

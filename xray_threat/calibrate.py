"""Calibration: make the scores honest, and check if that lowers false alarms.

Two facts to know before reading the results:

1. One global temperature makes the scores honest ("0.8 means right 80% of the
   time"), but it does not change their ORDER. So it cannot lower the false
   alarm rate at a fixed recall. Only a method that changes the order can:
   per-class calibration, or a second look at the bag (second_look.py).

2. Every PIDray "easy" bag holds one threat, so there are no clean bags from the
   same scanner. We use the rest of the bag: a box that does not touch the real
   threat is a false alarm. `false alarm rate` = share of bags with such a box
   above the threshold. We also test real clean bags from another scanner (DvXray).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from . import CLASSES
from .metrics import expected_calibration_error, iou_matrix
from .predict import ground_truth

EPS = 1e-5


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def nll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class Calibrator:
    """kind='temperature': p = sigmoid(z / T).  kind='per_class': p = sigmoid(a_c * z + b_c)."""

    def __init__(self, kind, params):
        self.kind, self.params = kind, params

    @classmethod
    def fit(cls, kind, scores, labels, hit):
        z, y = logit(scores), np.asarray(hit, float)
        if kind == "none":
            return cls(kind, {})
        if kind == "temperature":
            r = minimize(lambda t: nll(sigmoid(z / np.exp(t[0])), y), [0.0], method="Nelder-Mead")
            return cls(kind, {"T": float(np.exp(r.x[0]))})
        g = minimize(lambda w: nll(sigmoid(w[0] * z + w[1]), y), [1.0, 0.0], method="Nelder-Mead").x
        params = {}
        for c in CLASSES:
            m = np.asarray(labels) == c
            # Pull each class towards the shared fit, because val is small.
            f = lambda w: (nll(sigmoid(w[0] * z[m] + w[1]), y[m]) if m.any() else 0) + 0.02 * np.sum((w - g) ** 2)
            params[c] = minimize(f, g, method="Nelder-Mead").x.round(5).tolist()
        return cls(kind, params)

    def __call__(self, scores, labels):
        z = logit(scores)
        if self.kind == "none":
            return np.asarray(scores, float)
        if self.kind == "temperature":
            return sigmoid(z / self.params["T"])
        ab = np.array([self.params[c] for c in labels]).reshape(-1, 2)
        return sigmoid(ab[:, 0] * z + ab[:, 1])


def box_table(preds, gts, min_score=0.01):
    """One row per box: score, label, is it a correct detection?"""
    s, l, y = [], [], []
    for img, gt in gts.items():
        p = preds[img]
        if not p["boxes"]:
            continue
        iou = iou_matrix(p["boxes"], gt["boxes"]) if gt["boxes"] else np.zeros((len(p["boxes"]), 1))
        for k, sc in enumerate(p["scores"]):
            if sc >= min_score:
                same = [g for g, lab in enumerate(gt["labels"]) if lab == p["labels"][k]]
                s.append(sc)
                l.append(p["labels"][k])
                y.append(bool(same) and iou[k, same].max() >= 0.5)
    return np.array(s), np.array(l), np.array(y)


def bag_scores(preds, gts, cal):
    """Per bag: best score on the real threat, best score somewhere else in the bag."""
    hit, other = [], []
    for img, gt in gts.items():
        p = preds[img]
        h = o = 0.0
        if p["boxes"]:
            q = cal(p["scores"], p["labels"])
            b = np.array(p["boxes"])
            if gt["boxes"]:
                g = np.array(gt["boxes"])
                on = iou_matrix(b, g).max(1) >= 0.5
                iw = np.clip(np.minimum(b[:, None, 2], g[None, :, 2]) - np.maximum(b[:, None, 0], g[None, :, 0]), 0, None)
                ih = np.clip(np.minimum(b[:, None, 3], g[None, :, 3]) - np.maximum(b[:, None, 1], g[None, :, 1]), 0, None)
                area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-6)
                off = ((iw * ih).max(1) / area) < 0.1
                h = q[on].max() if on.any() else 0.0
                o = q[off].max() if off.any() else 0.0
            else:
                o = q.max()
        hit.append(h)
        other.append(o)
    return np.array(hit), np.array(other)


def threshold_at_recall(hit, recall):
    """Highest threshold that still flags `recall` of the threats."""
    return float(np.quantile(hit, 1 - recall, method="lower"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder with pred_val.json and pred_test.json")
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--external", default="data/external")
    ap.add_argument("--out", default="results/calibration.json")
    a = ap.parse_args()
    run, work = Path(a.run), Path(a.work)
    records = json.loads((work / "records.json").read_text())
    splits = json.loads((work / "splits.json").read_text())
    G = {s: ground_truth(records, splits[s]) for s in ("val", "test")}
    P = {s: json.loads((run / f"pred_{s}.json").read_text()) for s in G}
    clean = None
    if (run / "pred_dvxray.json").exists():
        clean = (json.loads((run / "pred_dvxray.json").read_text()),
                 json.loads((Path(a.external) / "dvxray.json").read_text()))

    sv, lv, yv = box_table(P["val"], G["val"])
    st, lt, yt = box_table(P["test"], G["test"])
    report = {"run": run.name, "methods": {}}
    for kind in ("none", "temperature", "per_class"):
        cal = Calibrator.fit(kind, sv, lv, yv)
        hv, _ = bag_scores(P["val"], G["val"], cal)
        ht, ot = bag_scores(P["test"], G["test"], cal)
        row = {"ece_test": round(expected_calibration_error(cal(st, lt), yt), 4),
               "nll_test": round(float(nll(cal(st, lt), yt)), 4)}
        if kind == "temperature":
            row["T"] = round(cal.params["T"], 3)
        for target in (0.95, 0.90, 0.80):
            thr = threshold_at_recall(hv, target)
            row[f"at_{int(target * 100)}"] = {
                "threshold": round(thr, 5), "test_recall": round(float((ht >= thr).mean()), 4),
                "false_alarm_rate": round(float((ot >= thr).mean()), 4) if thr > 0 else 1.0}
            if clean:
                _, oc = bag_scores(clean[0], clean[1], cal)
                row[f"at_{int(target * 100)}"]["false_alarm_rate_clean_bags_other_scanner"] = \
                    round(float((oc >= thr).mean()), 4) if thr > 0 else 1.0
        # Same recall on test itself: a fair picture of ranking quality, free of threshold luck.
        far = {}
        for target in (0.95, 0.90, 0.80):
            thr = threshold_at_recall(ht, target)
            far[str(target)] = round(float((ot >= thr).mean()), 4) if thr > 0 else 1.0
        row["far_at_exact_test_recall"] = far
        report["methods"][kind] = row

    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

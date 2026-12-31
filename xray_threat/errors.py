"""Why does the detector fail? Sort every mistake into one of five boxes.

For each real item: found / wrong name / box not tight / found but not sure / missed.
For each false alarm: on a real item (wrong name) or on nothing.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .loader import load_index
from .metrics import iou_matrix
from .taxonomy import ANNOTATED, THREATS


def explain(rows, preds, thr) -> dict:
    items, confused, small = Counter(), Counter(), defaultdict(list)
    alarms = Counter()
    for r, p in zip(rows, preds):
        known = set(ANNOTATED[r["source"]])
        k = [i for i, l in enumerate(p["labels"]) if l in known]
        boxes, sc = np.array([p["boxes"][i] for i in k]).reshape(-1, 4), np.array([p["scores"][i] for i in k])
        lab = [p["labels"][i] for i in k]
        gt = np.array([o["box"] for o in r["objects"]]).reshape(-1, 4)
        iou = iou_matrix(gt, boxes) if len(gt) and len(k) else np.zeros((len(gt), len(k)))
        for g, o in enumerate(r["objects"]):
            same = np.array([l == o["label"] for l in lab], bool)
            sure = sc >= thr
            v = iou[g] if len(k) else np.zeros(0)
            if (same & sure & (v >= 0.5)).any():
                why = "found"
            elif (~same & sure & (v >= 0.5)).any():
                why = "wrong name"
                confused[(o["label"], lab[int(np.argmax(np.where(~same & sure, v, -1)))])] += 1
            elif (same & sure & (v >= 0.2)).any():
                why = "box not tight"
            elif (same & (v >= 0.5) & (sc >= thr / 5)).any():
                why = "seen but not sure"
            else:
                why = "missed"
            items[why] += 1
            small[o["label"]].append((float(np.sqrt((gt[g][2] - gt[g][0]) * (gt[g][3] - gt[g][1]))), why == "found"))
        for j in np.where(sc >= thr)[0]:
            if lab[j] not in THREATS:
                continue
            best = iou[:, j].max() if len(gt) else 0
            alarms["right" if any(iou[g, j] >= 0.5 and o["label"] == lab[j] for g, o in enumerate(r["objects"])) else
                   "on a real item, wrong name or loose box" if best >= 0.2 else "on nothing"] += 1
    n = sum(items.values())
    size = np.array([x for v in small.values() for x in v])
    cut = np.quantile(size[:, 0], [1 / 3, 2 / 3])
    third = np.digitize(size[:, 0], cut)
    return {"items": n, "share": {k: round(v / n, 4) for k, v in items.most_common()},
            "threat_boxes_drawn": dict(alarms),
            "most_confused": [{"real": a, "said": b, "times": c} for (a, b), c in confused.most_common(8)],
            "found_by_size": {k: round(float(size[third == i, 1].mean()), 4) for i, k in enumerate(("small", "medium", "large"))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--thr", type=float, default=0.25)
    ap.add_argument("--out", default="results/errors.json")
    a = ap.parse_args()
    rows = load_index(split="test")
    rep = explain(rows, json.loads((Path(a.run) / "pred_test.json").read_text()), a.thr)
    rep["threshold"] = a.thr
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

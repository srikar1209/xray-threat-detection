"""Score a multi-scanner model: one row per scanner, one row per class.

Rule: on each scanner we score only the classes that this dataset labels. A phone
found in a SIXray bag is not counted as a mistake, because nobody labelled it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .infer import load_model, predict, size_of
from .loader import V3, load_index
from .metrics import average_precision
from .taxonomy import ANNOTATED, CLASSES, CORE, SOURCES, THREATS


def truth(rows):
    return {str(k): {"boxes": [o["box"] for o in r["objects"]], "labels": [o["label"] for o in r["objects"]]} for k, r in enumerate(rows)}


def by_source(rows, preds):
    for s in SOURCES:
        idx = [k for k, r in enumerate(rows) if r["source"] == s]
        if idx:
            part = [rows[k] for k in idx]
            yield s, part, truth(part), {str(j): preds[k] for j, k in enumerate(idx)}


def split_by_class(preds, gts, c):
    """Only boxes of class c. Makes scoring 10 times faster."""
    p = {}
    for i, v in preds.items():
        k = [j for j, l in enumerate(v["labels"]) if l == c]
        p[i] = {"boxes": [v["boxes"][j] for j in k], "scores": [v["scores"][j] for j in k], "labels": [c] * len(k)}
    return p, {i: {"boxes": [b for b, l in zip(g["boxes"], g["labels"]) if l == c], "labels": [c] * g["labels"].count(c)} for i, g in gts.items()}


def score(rows, preds, full=True) -> dict:
    out, cells = {"scanners": {}, "classes": {}}, {}
    for s, part, G, P in by_source(rows, preds):
        r = {}
        for c in ANNOTATED[s]:
            p, g = split_by_class(P, G, c)
            if sum(len(v["labels"]) for v in g.values()) < 5:
                continue
            r[c] = {"AP50": average_precision(p, g, c, 0.5)}
            if full:
                r[c]["AP50_95"] = float(np.mean([average_precision(p, g, c, t) for t in np.arange(0.5, 1.0, 0.05)]))
            cells[(s, c)] = r[c]
        out["scanners"][s] = {"bags": len(part), "mAP50": round(float(np.mean([v["AP50"] for v in r.values()])), 4),
                              **({"mAP50_95": round(float(np.mean([v["AP50_95"] for v in r.values()])), 4)} if full else {}),
                              "AP50": {c: round(v["AP50"], 4) for c, v in r.items()}}
    for c in CLASSES:
        v = [x["AP50"] for (s, k), x in cells.items() if k == c]
        if v:
            out["classes"][c] = {"AP50": round(float(np.mean(v)), 4), "scanners": len(v)}
    # The mean covers the six scanners of version 2. PIXray (version 3) is reported next to it, so versions can be compared.
    out["mean_over_scanners_mAP50"] = round(float(np.mean([v["mAP50"] for s, v in out["scanners"].items() if s in CORE])), 4)
    if full:
        out["mean_over_scanners_mAP50_95"] = round(float(np.mean([v["mAP50_95"] for v in out["scanners"].values()])), 4)
    out["threat_mAP50"] = round(float(np.mean([v["AP50"] for c, v in out["classes"].items() if c in THREATS])), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--index", default=V3)
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--flips", action="store_true", help="three looks: as it is, left-right, up-down. Saves the first look too")
    ap.add_argument("--imgsz", type=int, help="default: the size it learned with")
    ap.add_argument("--out")
    a = ap.parse_args()
    run, model, rep = Path(a.run), None, {}
    for s in a.splits:
        rows = load_index(a.index, s)
        f = run / f"pred_{s}{'_flips' if a.flips else ''}.json"
        if not f.exists():
            model = model or load_model(run / "last.pt")
            one, first = run / f"pred_{s}.json", []
            f.write_text(json.dumps(predict(model, rows, size_of(run, a.imgsz), flips=a.flips, first=first)))
            if a.flips and not one.exists():
                one.write_text(json.dumps(first))
        rep[s] = score(rows, json.loads(f.read_text()))
        print(s, {k: v["mAP50"] for k, v in rep[s]["scanners"].items()}, "mean", rep[s]["mean_over_scanners_mAP50"], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

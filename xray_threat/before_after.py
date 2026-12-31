"""Every version on the same test bags of the same six scanners.

Version 1 knows 10 classes, so all versions are scored only on classes that version 1
knows. Each version gets the pictures that it was made for: version 1 the full picture,
version 2 the bag at 640 px, version 3 the bag cut from the full-size scan.
The bags and the labels are the same.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .rare_items import CLASSES as V1
from .bagcrop import to_window
from .evaluate import by_source, split_by_class
from .infer import load_model, predict
from .loader import V2, load_index
from .metrics import average_precision
from .taxonomy import ANNOTATED, CORE


def shared_score(rows, preds):
    out = {}
    for s, _, G, P in by_source(rows, preds):
        ap = []
        for c in ANNOTATED[s]:
            if c in V1 and s in CORE:
                p, g = split_by_class(P, G, c)
                if sum(len(v["labels"]) for v in g.values()) >= 5:
                    ap.append(average_precision(p, g, c))
        if ap:
            out[s] = round(float(np.mean(ap)), 4)
    out["mean"] = round(float(np.mean(list(out.values()))), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="models/detector.pt")
    ap.add_argument("--old", nargs="*", default=["v2=runs/multi/main"], help="version 2: name=folder with pred_test.json")
    ap.add_argument("--new", nargs="+", required=True, help="version 3: name=folder with pred_test.json")
    ap.add_argument("--out", default="results/before_after.json")
    a = ap.parse_args()
    old, new, f = load_index(V2, "test"), load_index(split="test"), Path("runs/multi/v1_pred_test.json")
    names = lambda rows: sorted((r["source"], r["name"], len(r["objects"])) for r in rows if r["source"] in CORE)
    assert names(old) == names(new), "the test bags are not the same"
    if not f.exists():
        full = [{k: v for k, v in r.items() if k != "crop"} for r in old]
        p = predict(load_model(a.v1, V1), full, 352)
        for r, q in zip(old, p):
            q["boxes"] = to_window(q["boxes"], r["crop"]).clip(0, 1).round(4).tolist() if q["boxes"] else []
        f.write_text(json.dumps(p))
    rep = {"classes": V1, "test_bags": len(old), "v1": shared_score(old, json.loads(f.read_text()))}
    for rows, group in ((old, a.old), (new, a.new)):
        for item in group:
            name, folder = item.split("=")
            rep[name] = shared_score(rows, json.loads((Path(folder) / "pred_test.json").read_text()))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

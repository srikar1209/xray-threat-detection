"""Does the clean-bag rule help? Two small models, same bags, same order, one difference: on a clean bag every threat box counts as wrong, or not.

  python -m xray_threat.train --name clean_on  --rare 0 --steps 3000 --imgsz 320 --runs runs/v3
  python -m xray_threat.train --name clean_off --rare 0 --steps 3000 --imgsz 320 --runs runs/v3 --no-clean-rule
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from xray_threat.loader import load_index  # noqa: E402
from xray_threat.taxonomy import ANNOTATED, THREATS  # noqa: E402

R, rep = {s: load_index(split=s) for s in ("val", "test")}, {}


def best(rows, preds):
    return np.array([max((s for l, s in zip(p["labels"], p["scores"]) if l in THREATS), default=0) for p in preds])


for name in ("off", "on"):
    P = {s: json.loads(Path(f"runs/v3/clean_{name}/pred_{s}.json").read_text()) for s in R}
    has = {s: np.array([any(o["label"] in THREATS for o in r["objects"]) for r in R[s]]) for s in R}
    clean = np.array([not r["objects"] for r in R["test"]])
    known = unknown = 0
    for r, p, c in zip(R["test"], P["test"], clean):
        for l, s in zip(p["labels"], p["scores"]) if c else ():
            if s >= 0.25 and l in THREATS:
                known, unknown = known + (l in ANNOTATED[r["source"]]), unknown + (l not in ANNOTATED[r["source"]])
    limit = np.quantile(best(R["val"], P["val"])[has["val"]], 0.10, method="lower")
    top = best(R["test"], P["test"])
    rep[name] = {"clean_bags": int(clean.sum()), "false_boxes_per_100_clean_bags": {"labelled_classes": round(100 * known / clean.sum(), 1), "never_labelled_classes": round(100 * unknown / clean.sum(), 1)},
                 "bags_with_threat_found": round(float((top[has["test"]] >= limit).mean()), 4), "clean_bags_stopped": round(float((top[clean] >= limit).mean()), 4),
                 "mAP50": json.loads(Path(f"results/clean_{name}.json").read_text())["test"]["mean_over_scanners_mAP50"]}
Path("results/clean_rule.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))

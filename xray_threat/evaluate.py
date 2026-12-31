"""Score every run and write results/*.json. No number in the README is typed by hand."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import CLASSES, RARE
from .metrics import bootstrap_diff, found_images, recall_at, summarize, threshold_for_fp_rate
from .predict import ground_truth, yolo_predict

ARMS = ["real", "oversample", "naive", "physics", "diffusion"]
FP_BUDGET = 0.1        # at most 1 false box per 10 bags
SHARED = ["Gun", "Knife", "Wrench", "Pliers", "Scissors"]     # classes that SIXray also has


def cached(run: Path, name: str, keys, paths, imgsz) -> dict:
    f = run / f"pred_{name}.json"
    if not f.exists():
        f.write_text(json.dumps(dict(zip(map(str, keys), yolo_predict(str(run / "weights/last.pt"), paths, imgsz)))))
    return json.loads(f.read_text())


def score(pv, gv, pt, gt) -> dict:
    s = summarize(pt, gt, CLASSES)
    thr = threshold_for_fp_rate(pv, gv, CLASSES, FP_BUDGET)     # threshold comes from val, never test
    rec = {c: recall_at(pt, gt, c, thr) for c in CLASSES}
    return {"mAP50": s["mAP50"], "mAP50_95": s["mAP50_95"],
            "rare_AP50": float(np.mean([s["AP50"][c] for c in RARE])),
            "common_AP50": float(np.mean([s["AP50"][c] for c in CLASSES if c not in RARE])),
            "rare_recall": float(np.mean([rec[c] for c in RARE])), "threshold": thr,
            "AP50": s["AP50"], "recall": rec}


def mean_std(rows: list[dict], key):
    v = np.array([r[key] for r in rows])
    return {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
            "seeds": [round(float(x), 4) for x in v]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--external", default="data/external")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    runs, work, ext, out = Path(a.runs), Path(a.work), Path(a.external), Path(a.out)
    out.mkdir(exist_ok=True)
    records = json.loads((work / "records.json").read_text())
    splits = json.loads((work / "splits.json").read_text())
    G = {s: ground_truth(records, splits[s]) for s in ("val", "test")}
    six = json.loads((ext / "sixray_yolo_subset.json").read_text()) if (ext / "sixray_yolo_subset.json").exists() else {}

    arms, rare_hits, shift = {}, {}, {}
    for arm in ARMS:
        rows = []
        for run in sorted(runs.glob(f"yolo_{arm}_s*")):
            if not (run / "info.json").exists():
                continue
            size = json.loads((run / "info.json").read_text())["imgsz"]
            P = {s: cached(run, s, splits[s], [records[i]["path"] for i in splits[s]], size) for s in G}
            r = score(P["val"], G["val"], P["test"], G["test"])
            r["val_mAP50"] = summarize(P["val"], G["val"], CLASSES)["mAP50"]
            rows.append(r)
            rare_hits.setdefault(arm, []).append(np.concatenate(
                [found_images(P["test"], G["test"], c, r["threshold"]) for c in RARE]))
            if six:
                ps = cached(run, "sixray", list(six), [str(ext / "sixray_yolo_subset" / k) for k in six], size)
                shift.setdefault(arm, []).append(
                    {"sixray_mAP50": summarize(ps, six, SHARED)["mAP50"],
                     "pidray_mAP50": float(np.mean([r["AP50"][c] for c in SHARED]))})
        if rows:
            arms[arm] = {k: mean_std(rows, k) for k in
                         ("mAP50", "mAP50_95", "rare_AP50", "common_AP50", "rare_recall", "val_mAP50")}
            arms[arm]["AP50"] = {c: round(float(np.mean([r["AP50"][c] for r in rows])), 4) for c in CLASSES}
            arms[arm]["recall"] = {c: round(float(np.mean([r["recall"][c] for r in rows])), 4) for c in CLASSES}
            arms[arm]["n_seeds"] = len(rows)

    tests = {}
    for x, y in (("physics", "real"), ("physics", "oversample"), ("physics", "naive"), ("oversample", "real"),
                 ("diffusion", "oversample"), ("diffusion", "physics")):
        if x in rare_hits and y in rare_hits:
            hx, hy = np.mean(rare_hits[x], 0), np.mean(rare_hits[y], 0)
            tests[f"{x}_minus_{y}"] = {"rare_recall_change": round(float(hx.mean() - hy.mean()), 4),
                                       "ci95": bootstrap_diff(hx, hy)}

    families = {}
    for name in ("frcnn", "rtdetr"):
        for run in sorted(runs.glob(f"{name}_*_s*")):
            if (run / "pred_test.json").exists():
                r = score(*[json.loads((run / f"pred_{s}.json").read_text()) if k == 0 else G[s]
                            for s in ("val", "test") for k in (0, 1)])
                families[run.name] = {**{k: round(v, 4) for k, v in r.items() if isinstance(v, float)},
                                      "info": json.loads((run / "info.json").read_text())}

    report = {"n_test": len(G["test"]), "fp_budget_per_image": FP_BUDGET, "arms": arms,
              "rare_recall_tests": tests, "other_detectors": families,
              "domain_shift": {k: {m: mean_std(v, m) for m in v[0]} for k, v in shift.items()}}
    (out / "detection.json").write_text(json.dumps(report, indent=1))
    for k, v in arms.items():
        print(f"{k:11s} seeds={v['n_seeds']} mAP50={v['mAP50']['mean']:.3f}±{v['mAP50']['std']:.3f} "
              f"rareAP={v['rare_AP50']['mean']:.3f}±{v['rare_AP50']['std']:.3f} rareRecall={v['rare_recall']['mean']:.3f} "
              f"common={v['common_AP50']['mean']:.3f}")
    print(json.dumps(tests), json.dumps(report["domain_shift"]))
    for k, v in families.items():
        print(k, v)


if __name__ == "__main__":
    main()

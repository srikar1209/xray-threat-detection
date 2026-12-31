"""Second look: run the detector on the bag and on flipped copies, then average.

A real threat is usually found in every view. A random mistake often shows up in
only one. Averaging over views pushes such mistakes down. Unlike temperature
scaling, this changes the ORDER of the scores, so it can cut false alarms.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..fusion import FLIPS, fuse, unflip
from . import CLASSES
from .calibrate import Calibrator, bag_scores, box_table, threshold_at_recall
from .predict import ground_truth

def predict_views(weights, paths, imgsz):
    from .predict import yolo_predict
    import tempfile

    views = []
    for code in FLIPS:
        with tempfile.TemporaryDirectory() as tmp:
            use = paths
            if code is not None:
                use = []
                for k, p in enumerate(paths):
                    q = f"{tmp}/{k:05d}.png"
                    cv2.imwrite(q, cv2.flip(cv2.imread(p), code))
                    use.append(q)
            views.append(yolo_predict(weights, use, imgsz, conf=0.005))
    out = []
    for k, p in enumerate(paths):
        h, w = cv2.imread(p).shape[:2]
        out.append(fuse([{**v[k], "boxes": unflip(v[k]["boxes"], c, w, h)} for v, c in zip(views, FLIPS)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--imgsz", type=int, default=352)
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--external", default="data/external")
    ap.add_argument("--out", default="results/rare_items/second_look.json")
    ap.add_argument("--save", help="write calibration and triage thresholds here, for the served model")
    ap.add_argument("--clear-recall", type=float, default=0.90, help="share of threats that must not be cleared")
    a = ap.parse_args()
    run, work, ext = Path(a.run), Path(a.work), Path(a.external)
    records = json.loads((work / "records.json").read_text())
    splits = json.loads((work / "splits.json").read_text())
    G = {s: ground_truth(records, splits[s]) for s in ("val", "test")}
    paths = {s: [records[i]["path"] for i in splits[s]] for s in G}
    G["dvxray"] = json.loads((ext / "dvxray.json").read_text())
    paths["dvxray"] = [str(ext / "dvxray" / k) for k in G["dvxray"]]
    report = {}
    for name in ("one_look", "second_look"):
        P = {}
        for s in G:
            f = run / (f"pred_{s}.json" if name == "one_look" else f"pred_{s}_flips.json")
            if not f.exists():
                f.write_text(json.dumps(dict(zip(G[s], predict_views(str(run / "weights/last.pt"), paths[s], a.imgsz)))))
            P[s] = json.loads(f.read_text())
        cal = Calibrator.fit("per_class", *box_table(P["val"], G["val"]))
        hv, _ = bag_scores(P["val"], G["val"], cal)
        ht, ot = bag_scores(P["test"], G["test"], cal)
        _, oc = bag_scores(P["dvxray"], G["dvxray"], cal)
        report[name] = {"calibration": cal.params}
        for target in (0.9, 0.85, 0.8):
            fair = threshold_at_recall(ht, target)      # same recall on test for both methods
            thr = threshold_at_recall(hv, target)       # what you would get in practice
            report[name][str(target)] = {
                "false_alarm_rate_at_exact_recall": round(float((ot >= fair).mean()), 4) if fair > 0 else 1.0,
                "clean_other_scanner_at_exact_recall": round(float((oc >= fair).mean()), 4) if fair > 0 else 1.0,
                "val_threshold": thr, "test_recall": round(float((ht >= thr).mean()), 4),
                "false_alarm_rate": round(float((ot >= thr).mean()), 4),
                "clean_other_scanner": round(float((oc >= thr).mean()), 4)}
        report[name]["_test"] = (ht, ot)

    # Triage thresholds for the served model. Chosen on val only.
    cal = Calibrator("per_class", report["second_look"]["calibration"])
    hv, ov = bag_scores(P["val"], G["val"], cal)
    low = threshold_at_recall(hv, a.clear_recall)
    high = next((float(t) for t in np.unique(np.concatenate([hv, ov])) if (ov >= t).mean() <= 0.01), 1.0)
    high = max(high, low)

    def share(x):
        return {"clear": round(float((x < low).mean()), 4), "review": round(float(((x >= low) & (x < high)).mean()), 4),
                "alarm": round(float((x >= high).mean()), 4)}

    ht, ot = report["second_look"]["_test"]
    _, oc = bag_scores(P["dvxray"], G["dvxray"], cal)
    report["triage"] = {"low": low, "high": high, "clear_recall_target": a.clear_recall, "threats": share(ht),
                        "same_bags_without_the_threat": share(ot), "clean_bags_other_scanner": share(oc)}
    if a.save:
        Path(a.save).write_text(json.dumps({"classes": CLASSES, "calibration": cal.params, "low": low, "high": high}, indent=1))

    # Interval for the change in false alarms at the same recall: resample bags.
    (h1, o1), (h2, o2) = report["one_look"].pop("_test"), report["second_look"].pop("_test")
    rng = np.random.default_rng(0)
    for target in (0.9, 0.85, 0.8):
        diffs = []
        for _ in range(1000):
            i = rng.integers(0, len(h1), len(h1))
            f1 = (o1[i] >= max(threshold_at_recall(h1[i], target), 1e-9)).mean()
            f2 = (o2[i] >= max(threshold_at_recall(h2[i], target), 1e-9)).mean()
            diffs.append(f2 / max(f1, 1e-9) - 1)
        base = report["one_look"][str(target)]["false_alarm_rate_at_exact_recall"]
        new = report["second_look"][str(target)]["false_alarm_rate_at_exact_recall"]
        report[f"relative_change_at_{target}"] = {"change": round(new / base - 1, 4),
                                                  "ci95": np.quantile(diffs, [0.025, 0.975]).round(4).tolist()}
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: ({m: n for m, n in v.items() if m != "calibration"}) for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()

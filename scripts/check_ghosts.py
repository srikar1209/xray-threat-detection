"""Threats that a scanner's dataset never labels. mAP cannot see them, because there are no labels to compare with.

Two questions, for each model:
  1. Ghosts: in how many test bags does the model draw such a threat? These items are rare, so almost every box is wrong.
  2. Hidden items: put one such threat into the bag with physics (cut out of a TEST scan of another dataset). Is it found?
A good model has few ghosts AND finds the hidden items. `python scripts/check_ghosts.py v2=runs/multi/main v3=runs/v3/s640 ...`
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from xray_threat.infer import load_model, predict, size_of  # noqa: E402
from xray_threat.loader import V2, Bags, load_index, read  # noqa: E402
from xray_threat.metrics import iou_matrix  # noqa: E402
from xray_threat.taxonomy import ANNOTATED, CLASSES, SOURCES, THREATS  # noqa: E402

LIMIT, SCANNERS = 0.5, ("sixray", "opixray", "clcxray")          # no clean bags there, so the training rule for clean bags cannot help


def never(source):
    return [c for c in THREATS if c not in ANNOTATED[source]]


def ghosts(rows, preds):
    bags, hit, names = Counter(), Counter(), Counter()
    for r, p in zip(rows, preds):
        s = r["source"]
        found = {l for l, v in zip(p["labels"], p["scores"]) if v >= LIMIT and l in never(s)}
        bags[s] += 1
        hit[s] += bool(found)
        names.update(found)
    by = {s: round(hit[s] / bags[s], 4) for s in SOURCES if bags[s]}
    return {"by_scanner": by, "mean": round(float(np.mean([by[s] for s in SCANNERS])), 4), "bags_by_item": dict(names.most_common(6))}


def hide(split="test", per_scanner=150, folder=Path("data/hidden")):
    """One never-labelled threat pasted into each bag. Items and bags both come from the given split."""
    index = folder / f"{split}.json"
    if index.exists():
        return json.loads(index.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    rows, rng, out = load_index(split=split), np.random.default_rng(0), []
    tool = Bags(rows, [], 640, paste=1.0)
    every = tool.cutouts
    for s in SCANNERS:
        names, n = [c for c in never(s) if c in every], 0
        for i in rng.permutation(tool.by_source[s]):
            c = names[n % len(names)]
            tool.cutouts = {c: every[c]}
            img, boxes = tool._paste(read(rows[i]), np.zeros((0, 5)), rng)
            if not len(boxes):
                continue
            path = folder / f"{split}_{s}_{n:03d}.png"
            cv2.imwrite(str(path), img)
            out.append({"path": str(path), "source": s, "objects": [{"label": CLASSES[int(boxes[0][0])], "box": boxes[0][1:].tolist()}]})
            n += 1
            if n == per_scanner:
                break
    index.write_text(json.dumps(out))
    return out


def found(rows, preds):
    hit, n = Counter(), Counter()
    for r, p in zip(rows, preds):
        o = r["objects"][0]
        k = [j for j, (l, v) in enumerate(zip(p["labels"], p["scores"])) if v >= LIMIT and l == o["label"]]
        ok = bool(k) and iou_matrix([p["boxes"][j] for j in k], [o["box"]]).max() >= 0.5
        for key in (o["label"], r["source"], "all"):
            hit[key] += ok
            n[key] += 1
    return {k: round(hit[k] / n[k], 4) for k in n}


if __name__ == "__main__":
    split, rep = "test", {}
    for item in sys.argv[1:]:
        if item in ("val", "test"):
            split = item
            continue
        name, run = item.split("=")
        old = run.startswith("runs/multi")
        rows, f = load_index(V2, split) if old else load_index(split=split), Path(run) / f"pred_{split}.json"
        hidden = hide(split)
        rep[name] = {"hidden_bags": len(hidden), "hidden": found(hidden, predict(load_model(Path(run) / "last.pt"), hidden, size_of(run) if (Path(run) / "info.json").exists() else 416))}
        if f.exists():
            rep[name]["ghosts"] = ghosts(rows, json.loads(f.read_text()))
        print(name, json.dumps(rep[name]), flush=True)
    if split == "test":
        Path("results/ghosts.json").write_text(json.dumps(rep, indent=1))

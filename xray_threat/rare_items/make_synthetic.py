"""Make the synthetic training bags of the study: physics paste and, to compare, sticker paste.

Fairness rule: the threats come only from the 50 real training pictures per rare class. The bags are
training pictures too. Nothing comes from val or test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..synth import WHITE, bag_mask, cut_out, remove_background, thickness, transform
from . import CPU_CONFIG, RARE
from .data import yolo_line


def blend(bag: np.ndarray, patch: np.ndarray, mask: np.ndarray, x: int, y: int, mode: str) -> np.ndarray:
    out = bag.copy()
    h, w = mask.shape
    roi = out[y:y + h, x:x + w]
    if mode == "physics":
        out[y:y + h, x:x + w] = cv2.multiply(roi, patch, scale=1 / WHITE)
    elif mode == "naive":
        out[y:y + h, x:x + w] = np.where(mask[..., None] > 0, patch, roi)
    else:
        raise ValueError(mode)
    return out


def quality(bag, patch, mask, x, y, inside, taken_box) -> str | None:
    """Return a reason to reject this placement, or None if it is fine."""
    h, w = mask.shape
    m = mask > 0
    if inside[y:y + h, x:x + w][m].mean() < 0.95:
        return "outside_bag"
    # Visible: the threat must still change the picture enough to be seen.
    before = bag[y:y + h, x:x + w][m].astype(np.float32).mean(1)
    after = before * patch[m].astype(np.float32).mean(1) / WHITE
    if (before - after).mean() < 20:
        return "not_visible"
    if taken_box is not None:
        tx1, ty1, tx2, ty2 = taken_box
        iw = max(0, min(x + w, tx2) - max(x, tx1))
        ih = max(0, min(y + h, ty2) - max(y, ty1))
        if iw * ih > 0.5 * min(w * h, (tx2 - tx1) * (ty2 - ty1)):
            return "covers_other_item"
    return None


def generate(records, train_ids, out: Path, per_class: int, mode: str, seed: int, items=None, tag=None) -> dict:
    """`items` replaces the real cut-outs, for example with new ones from item_diffusion.py. Each is used once."""
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    cutouts = {c: [] for c in RARE}
    for i in train_ids:
        r = records[i]
        if r["label"] in RARE:
            img = cv2.imread(r["path"])
            patch, m = cut_out(img, r["objects"][0]["poly"])
            rel = max(m.shape) / max(img.shape[:2])
            cutouts[r["label"]].append((remove_background(patch, m), m, rel))
    backgrounds = [i for i in train_ids if records[i]["label"] not in RARE]
    stats = {"made": 0, "outside_bag": 0, "not_visible": 0, "covers_other_item": 0, "too_big": 0}
    for c in RARE:
        made = 0
        while made < per_class:
            r = records[backgrounds[rng.integers(len(backgrounds))]]
            patch0, m0, rel = cutouts[c][rng.integers(len(cutouts[c]))]
            if items:
                patch0, m0, rel = items[c][made % len(items[c])]
            angle, flip = rng.uniform(0, 360), rng.random() < 0.5
            thick = rng.uniform(0.75, 1.3)
            bag = cv2.imread(r["path"])
            H, W = bag.shape[:2]
            # Same size relative to the image as the real one, plus or minus 25%.
            scale = rel * max(H, W) / max(m0.shape) * rng.uniform(0.75, 1.25)
            patch, m = transform(patch0, m0, angle, scale, flip)
            patch = thickness(patch, thick)
            h, w = m.shape
            if h >= H or w >= W or (m > 0).sum() < 40:
                stats["too_big"] += 1
                continue
            inside = bag_mask(bag)
            box = r["objects"][0]["box"]
            for _ in range(15):
                x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
                why = quality(bag, patch, m, x, y, inside, box)
                if why is None:
                    break
                stats[why] += 1
            else:
                continue
            img = blend(bag, patch, m, x, y, mode)
            ys, xs = np.where(m > 0)
            new_box = [x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1]
            name = f"syn_{tag or mode}_{c.lower()}_{made:04d}"
            cv2.imwrite(str(out / "images" / f"{name}.png"), img)
            lines = [yolo_line(o["label"], o["box"], r["w"], r["h"]) for o in r["objects"]]
            lines.append(yolo_line(c, new_box, W, H))
            (out / "labels" / f"{name}.txt").write_text("\n".join(lines))
            made += 1
            stats["made"] += 1
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CPU_CONFIG)
    ap.add_argument("--work", default="data/work")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    work = Path(a.work)
    records = json.loads((work / "records.json").read_text())
    train = json.loads((work / "splits.json").read_text())["train"]
    report = {}
    for mode in ("physics", "naive"):
        # Same seed: both modes get the same bags, items and places. Only the blend differs.
        report[mode] = generate(records, train, work / f"syn_{mode}",
                                cfg["synth"]["per_rare_class"], mode, cfg["seed"])
    (work / "synth_info.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

"""Physics-aware synthetic data for rare threats.

The idea. X-rays pass through stacked objects. Beer-Lambert says the light that
gets through is I = I0 * exp(-sum of mu * thickness). So for two stacked objects
the transmissions MULTIPLY:

    pixel_of_stack / white = (pixel_of_bag / white) * (pixel_of_threat / white)

A normal copy-paste covers the bag, like a sticker on a photo. That never
happens in a real X-ray. Multiplying keeps the bag visible through the threat.

Fairness rule: threat cut-outs come only from the 50 real training images per
rare class. Backgrounds are also training images. Nothing from val or test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import CLASSES, RARE
from .data import yolo_line

WHITE = 255.0


def cut_out(img: np.ndarray, poly, pad: int = 3):
    """Cut a threat with its polygon mask. Outside the mask is white (nothing there)."""
    pts = np.round(np.array(poly)).astype(np.int32)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    x, y, w, h = cv2.boundingRect(pts)
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    patch, m = img[y1:y2, x1:x2].copy(), mask[y1:y2, x1:x2]
    patch[m == 0] = 255
    return patch, m


def remove_background(patch: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Divide out what the threat was lying on.

    The cut-out holds threat * old bag. We estimate the old bag as the lightest
    level inside the mask and divide by it, so it is not counted twice.
    """
    inside = patch[mask > 0].astype(np.float32)
    if len(inside) == 0:
        return patch
    level = np.clip(np.percentile(inside, 97, axis=0), 120, 255)
    out = patch.astype(np.float32) * (WHITE / level)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[mask == 0] = 255
    return out


def transform(patch, mask, angle, scale, flip):
    """Rotate, scale, flip on a white canvas."""
    if flip:
        patch, mask = patch[:, ::-1], mask[:, ::-1]
    h, w = mask.shape
    c, s = abs(np.cos(np.radians(angle))) * scale, abs(np.sin(np.radians(angle))) * scale
    W, H = int(np.ceil(h * s + w * c)) + 2, int(np.ceil(h * c + w * s)) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    p = cv2.warpAffine(patch.copy(), M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    m = cv2.warpAffine(mask.copy(), M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    return p, m


def thickness(patch: np.ndarray, factor: float) -> np.ndarray:
    """Beer-Lambert again: a part `factor` times thicker has transmission T ** factor."""
    lut = (WHITE * (np.arange(256) / WHITE) ** factor).round().astype(np.uint8)
    return cv2.LUT(patch, lut)


def bag_mask(img: np.ndarray) -> np.ndarray:
    """Where the bag is: the filled outline of everything that is not white."""
    dark = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 235).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark)
    keep = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 60])
    ys, xs = np.where(keep)
    out = np.zeros(img.shape[:2], np.uint8)
    if len(xs) > 10:
        hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
        cv2.fillConvexPoly(out, hull, 1)
    return out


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
    ap.add_argument("--config", default="configs/cpu.yaml")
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

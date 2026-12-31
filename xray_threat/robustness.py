"""How much does the detector lose when the picture gets worse?

Seven kinds of damage, three strengths each. All of them happen in real life: a
noisy detector line, a tired X-ray tube (darker), JPEG over a slow network, a
grey-only screen, an unknown colour palette.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .evaluate_multi import score
from .infer import load_model, predict, size_of
from .loader import load_index

DAMAGE = {
    "noise": lambda im, s, g: np.clip(im + g.normal(0, (8, 20, 35)[s], im.shape), 0, 255).astype(np.uint8),
    "blur": lambda im, s, g: cv2.GaussianBlur(im, (0, 0), (0.8, 1.5, 2.5)[s]),
    "jpeg": lambda im, s, g: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, (40, 20, 8)[s]])[1], 1),
    "darker": lambda im, s, g: cv2.LUT(im, (255 * (np.arange(256) / 255) ** (1.4, 2.0, 3.0)[s]).astype(np.uint8)),
    "lighter": lambda im, s, g: cv2.LUT(im, (255 * (np.arange(256) / 255) ** (0.7, 0.5, 0.33)[s]).astype(np.uint8)),
    "dead lines": lambda im, s, g: _lines(im, (2, 6, 14)[s], g),
    "other colours": lambda im, s, g: _palette(im, s),
}


def _lines(im, n, g):
    im = im.copy()
    im[g.integers(0, im.shape[0], n)] = 0
    return im


def _palette(im, s):
    if s == 0:
        return cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return im[:, :, [1, 2, 0]] if s == 1 else im[:, :, [2, 0, 1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--imgsz", type=int, help="default: the size it learned with")
    ap.add_argument("--n", type=int, default=150, help="test bags per scanner")
    ap.add_argument("--out", default="results/robustness.json")
    a = ap.parse_args()
    a.imgsz = size_of(a.run, a.imgsz)
    rows, rng = load_index(split="test"), np.random.default_rng(0)
    pick = []
    for s in sorted({r["source"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["source"] == s and r["objects"]]
        pick += [rows[i] for i in sorted(rng.choice(idx, min(a.n, len(idx)), replace=False))]
    model = load_model(Path(a.run) / "last.pt")
    base = score(pick, predict(model, pick, a.imgsz), full=False)["mean_over_scanners_mAP50"]
    rep = {"bags": len(pick), "clean": base, "damage": {}}
    for name, fn in DAMAGE.items():
        rep["damage"][name] = []
        for s in range(3):
            g = np.random.default_rng(s)
            m = score(pick, predict(model, pick, a.imgsz, change=lambda im: np.ascontiguousarray(fn(im, s, g))), full=False)
            rep["damage"][name].append(m["mean_over_scanners_mAP50"])
        print(name, rep["damage"][name], flush=True)
        Path(a.out).write_text(json.dumps(rep, indent=1))
    rep["mean_kept"] = round(float(np.mean([v for d in rep["damage"].values() for v in d]) / base), 4)
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

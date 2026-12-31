"""Is this picture from a scanner the model knows? A small alarm for the live system.

We describe a picture with simple numbers (colours, brightness, contrast, sharpness)
and measure how far it is from the training pictures (Mahalanobis distance). A new
scanner is far away, so the service can say "do not trust me here" instead of
failing in silence.

Test: hide one scanner, build the check on the others, see if the hidden one is noticed.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .taxonomy import SOURCES


def describe(img: np.ndarray) -> np.ndarray:
    """18 numbers about how the picture looks. Nothing about what is in the bag."""
    img = cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA)
    hsv, grey = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = grey < 235
    px, sat = img[ink].astype(np.float32) if ink.sum() > 50 else img.reshape(-1, 3).astype(np.float32), hsv[..., 1].astype(np.float32)
    hue = np.histogram(hsv[..., 0][ink & (hsv[..., 1] > 30)], bins=6, range=(0, 180))[0].astype(np.float32)
    hue = np.sqrt(hue / max(1.0, hue.sum()))
    lap = cv2.Laplacian(grey, cv2.CV_32F)
    return np.concatenate([px.mean(0) / 255, px.std(0) / 128, [sat.mean() / 128, sat.std() / 128, ink.mean(), np.log1p(lap.std()) / 4,
                           np.percentile(grey, 5) / 255, np.median(np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])) / 255], hue]).astype(np.float64)


class DriftCheck:
    """One centre and one spread per known scanner. Distance = distance to the nearest scanner."""

    def __init__(self, centres, whiten, limit):
        self.centres, self.whiten, self.limit = [np.asarray(x) for x in (centres, whiten)] + [limit]

    @classmethod
    def fit(cls, feats, source, quantile=0.99):
        names = sorted(set(source))
        centres, whiten = [], []
        for s in names:
            f = feats[source == s]
            cov = np.cov(f.T) + 1e-3 * np.eye(f.shape[1])
            centres.append(f.mean(0))
            whiten.append(np.linalg.cholesky(np.linalg.inv(cov)))
        d = cls(centres, whiten, 0)
        d.limit = float(np.quantile(d.distance(feats), quantile))
        return d

    def distance(self, f):
        f = np.atleast_2d(f)
        return np.min([np.linalg.norm((f - c) @ w, axis=1) for c, w in zip(self.centres, self.whiten)], axis=0)

    def to_json(self):
        return {"centres": np.round(self.centres, 5).tolist(), "whiten": np.round(self.whiten, 4).tolist(), "limit": round(self.limit, 4)}

    @classmethod
    def from_json(cls, d):
        return cls(d["centres"], d["whiten"], d["limit"])


def _one(row):
    from .loader import read
    cv2.setNumThreads(1)
    return describe(read(row))


def main():
    from .loader import load_index

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600, help="pictures per scanner and split")
    ap.add_argument("--save", default="models/drift.json")
    ap.add_argument("--out", default="results/drift.json")
    a = ap.parse_args()
    rng, F, S = np.random.default_rng(0), {}, {}
    for split in ("train", "test"):
        rows = load_index(split=split)
        pick = [rows[i] for s in SOURCES for i in rng.permutation([k for k, r in enumerate(rows) if r["source"] == s])[:a.n]]
        with ProcessPoolExecutor() as ex:
            F[split] = np.stack(list(ex.map(_one, pick, chunksize=50)))
        S[split] = np.array([r["source"] for r in pick])
    rep = {"hidden_scanner_noticed": {}, "false_warnings": {}}
    for s in SOURCES:
        keep = S["train"] != s
        d = DriftCheck.fit(F["train"][keep], S["train"][keep])
        rep["hidden_scanner_noticed"][s] = round(float((d.distance(F["test"][S["test"] == s]) > d.limit).mean()), 4)
    full = DriftCheck.fit(F["train"], S["train"])
    for s in SOURCES:
        rep["false_warnings"][s] = round(float((full.distance(F["test"][S["test"] == s]) > full.limit).mean()), 4)
    rep["mean_noticed"] = round(float(np.mean(list(rep["hidden_scanner_noticed"].values()))), 4)
    rep["mean_false_warnings"] = round(float(np.mean(list(rep["false_warnings"].values()))), 4)
    Path(a.save).write_text(json.dumps(full.to_json()))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

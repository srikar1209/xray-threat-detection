"""What does the model look at? Heat maps, and a test that they mean something.

EigenCAM: take the feature maps just before the detection head, find their main
pattern (first principal component), and draw it over the bag.
GradCAM: the same feature maps, weighted by how much each one pushes the score of
the best box. It answers "why this box?".

Test 1, pointing game: is the hottest pixel inside the real item?
Test 2, deletion: cover the hottest 10% of the bag. Does the score fall more than
when we cover a random 10%?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .infer import load_model, size_of
from .loader import letterbox, load_index, read
from .taxonomy import CLASSES, THREATS

IDX = [CLASSES.index(c) for c in THREATS]


class Looker:
    def __init__(self, path, size, layer=-2):
        self.model, self.size = load_model(path).to("cpu").float(), size
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.layers = self.model.model[-1].f                    # the three feature maps that enter the head
        self.keep = {}
        for i in self.layers:
            self.model.model[i].register_forward_hook(lambda m, a, o, i=i: self.keep.__setitem__(i, o))

    def tensor(self, img):
        sq, r, left, top = letterbox(img, self.size)
        return torch.from_numpy(sq[:, :, ::-1].transpose(2, 0, 1).copy())[None].float() / 255, (r, left, top)

    def score(self, x):
        y = self.model(x)
        y = y[0] if isinstance(y, (tuple, list)) else y
        return y[0, 4:][IDX]                                    # threat classes x anchors

    def _up(self, m):
        m = np.maximum(m, 0)
        m = cv2.resize(m.astype(np.float32), (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        return m / (m.max() + 1e-9)

    def gradcam(self, x, label=None):
        x = x.clone().requires_grad_(True)
        s = self.score(x)
        s = s[THREATS.index(label)] if label else s
        best = s.max()
        maps = [self.keep[i] for i in self.layers]
        grads = torch.autograd.grad(best, maps, allow_unused=True)
        out = np.zeros((self.size, self.size), np.float32)
        for f, g in zip(maps, grads):
            if g is not None and g.abs().max() > 0:
                out += self._up((f * g).sum(1)[0].detach().numpy())      # location-aware weights
        return out / (out.max() + 1e-9), float(best)

    @torch.no_grad()
    def eigencam(self, x):
        self.score(x)
        out = np.zeros((self.size, self.size), np.float32)
        for i in self.layers:
            f = self.keep[i][0]
            c, h, w = f.shape
            a = f.reshape(c, -1).T
            a = a - a.mean(0)
            v = torch.linalg.svd(a, full_matrices=False)[2][0]
            m = (a @ v).reshape(h, w).numpy()
            out += self._up(m if abs(m.max()) > abs(m.min()) else -m)
        return out / out.max()


def overlay(img, cam, size, meta):
    r, left, top = meta
    h, w = img.shape[:2]
    c = cam[top:top + round(h * r), left:left + round(w * r)]
    c = cv2.resize(c, (w, h))
    heat = cv2.applyColorMap((255 * c).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = (0.65 * c)[..., None]
    return (img * (1 - a) + heat * a).astype(np.uint8)


def cover(x, mask):
    y = x.clone()
    y[0][:, torch.from_numpy(mask)] = 0.9
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=60, help="bags per scanner")
    ap.add_argument("--imgsz", type=int, help="default: the size it learned with")
    ap.add_argument("--out", default="results/explain.json")
    a = ap.parse_args()
    a.imgsz = size_of(a.run, a.imgsz)
    rows, rng = load_index(split="test"), np.random.default_rng(0)
    look = Looker(Path(a.run) / "last.pt", a.imgsz)
    hit, drop, rep = {"gradcam": [], "eigencam": [], "random": []}, {"hot": [], "random": []}, {}
    for s in ("pidray", "sixray", "opixray", "clcxray", "dvxray", "pixray"):
        idx = [i for i, r in enumerate(rows) if r["source"] == s and any(o["label"] in THREATS for o in r["objects"])]
        for i in rng.choice(idx, a.n, replace=False):
            r, img = rows[i], read(rows[i])
            x, (k, left, top) = look.tensor(img)
            h, w = img.shape[:2]
            cam, before = look.gradcam(x)
            eig = look.eigencam(x)
            inside = np.zeros((a.imgsz, a.imgsz), bool)
            for o in r["objects"]:
                if o["label"] in THREATS:
                    b = o["box"]
                    inside[int(b[1] * h * k + top):int(np.ceil(b[3] * h * k + top)), int(b[0] * w * k + left):int(np.ceil(b[2] * w * k + left))] = True
            bag = np.zeros_like(inside)
            bag[top:top + round(h * k), left:left + round(w * k)] = True
            hit["random"].append(float(inside[bag].mean()))
            for name, m in (("gradcam", cam), ("eigencam", eig)):
                m = np.where(bag, m, -1)
                hit[name].append(bool(inside[np.unravel_index(np.argmax(m), m.shape)]))
            if before > 0.25:
                n = int(0.10 * bag.sum())
                hot = np.zeros_like(bag)
                hot[np.unravel_index(np.argsort(-np.where(bag, cam, -1), axis=None)[:n], bag.shape)] = True
                blocks = cv2.resize(rng.random((26, 26)).astype(np.float32), (a.imgsz, a.imgsz), interpolation=cv2.INTER_NEAREST)
                rnd = np.zeros_like(bag)
                rnd[np.unravel_index(np.argsort(-np.where(bag, blocks, -1), axis=None)[:n], bag.shape)] = True
                with torch.no_grad():
                    for name, m in (("hot", hot), ("random", rnd)):
                        drop[name].append(1 - float(look.score(cover(x, m)).max()) / before)
    rep = {"bags": len(hit["gradcam"]), "hottest_pixel_on_the_item": {k: round(float(np.mean(v)), 4) for k, v in hit.items()},
           "score_drop_when_covering_10_percent": {k: round(float(np.mean(v)), 4) for k, v in drop.items()}, "bags_in_cover_test": len(drop["hot"])}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

"""Images in, training batches out. All augmentation is here, in OpenCV."""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch

from .bagcrop import cut
from .taxonomy import ANNOTATED, INDEX, SOURCES, THREATS

SHARE = {"pidray": 0.18, "sixray": 0.14, "opixray": 0.11, "clcxray": 0.11, "dvxray": 0.22, "hixray": 0.13, "pixray": 0.11}
PASTE = {"pidray": ("Gun", "Bullet", "Handcuffs", "Baton", "Hammer", "Lighter"),            # one item per scan, exact outlines
         "pixray": ("Knife", "Scissors", "Wrench", "Pliers", "Screwdriver", "Dart", "Lighter", "Gun")}


def annotated_mask() -> torch.Tensor:
    """sources x classes: 1 where the dataset labels this class."""
    m = torch.zeros(len(SOURCES), len(INDEX))
    for s, classes in ANNOTATED.items():
        for c in classes:
            m[SOURCES.index(s), INDEX[c]] = 1
    return m


def threat_mask() -> torch.Tensor:
    m = torch.zeros(len(INDEX), dtype=torch.bool)
    m[[INDEX[c] for c in THREATS]] = True
    return m


def sampling_weights(rows) -> np.ndarray:
    """Show rare classes more often (square-root rule), and give each scanner a fixed share."""
    count = np.zeros(len(INDEX))
    for r in rows:
        for c in {o["label"] for o in r["objects"]}:
            count[INDEX[c]] += 1
    need = np.sqrt(count.max() / np.maximum(count, 1))
    w = np.array([max((need[INDEX[o["label"]]] for o in r["objects"]), default=np.median(need)) for r in rows])
    src = np.array([r["source"] for r in rows])
    present = [s for s in SOURCES if (src == s).any()]
    total = sum(SHARE[s] for s in present)
    clean = np.array([not r["objects"] for r in rows])
    for s in present:
        m, empty = src == s, (src == s) & clean
        most = 0.4 / 0.6 * w[m & ~clean].sum()                   # at most 40% clean bags, however many we have
        if empty.any() and 0 < most < w[empty].sum():
            w[empty] *= most / w[empty].sum()
        w[m] *= SHARE[s] / total / w[m].sum()
    return w / w.sum()


def read(row) -> np.ndarray:
    """The scan, cut to the bag. All boxes in the index are relative to this picture."""
    img = cv2.imread(row["path"], cv2.IMREAD_COLOR)
    return cut(img, row["crop"]) if row.get("crop") else img


def letterbox(img, size, fill=114):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), fill, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    return out, r, left, top


class Bags(torch.utils.data.Dataset):
    """Item k of the training run is always the same bag with the same augmentation, so a run can stop and continue."""

    def __init__(self, rows, order, size, seed=0, mosaic=0.12, paste=0.2):
        self.rows, self.order, self.size, self.seed = rows, order, size, seed
        self.mosaic, self.paste_p = mosaic, paste
        self.by_source = {s: np.array([i for i, r in enumerate(rows) if r["source"] == s]) for s in SOURCES}
        self.cutouts = self._cutouts() if paste else {}

    def __len__(self):
        return len(self.order)

    # ------------------------------------------------ physics paste, on the fly
    def _cutouts(self, per_class=60):
        from .synth import cut_out, remove_background

        rng, out = np.random.default_rng(0), {}
        for source, names in PASTE.items():
            alone = {}
            for i in self.by_source[source]:
                objs = self.rows[i]["objects"]
                for k, o in enumerate(objs):                    # only items that lie alone, so the cut-out is clean
                    x1, y1, x2, y2 = o["box"]
                    if "poly" in o and all(min(x2, q["box"][2]) <= max(x1, q["box"][0]) or min(y2, q["box"][3]) <= max(y1, q["box"][1])
                                           for j, q in enumerate(objs) if j != k):
                        alone.setdefault(o["label"], []).append((i, k))
            for c in names:
                found = alone.get(c, [])
                for j in rng.permutation(len(found))[:per_class]:
                    i, k = found[j]
                    img = read(self.rows[i])
                    h, w = img.shape[:2]
                    patch, mask = cut_out(img, np.array(self.rows[i]["objects"][k]["poly"][0]).reshape(-1, 2) * [w, h])
                    if (mask > 0).sum() > 80:
                        out.setdefault(c, []).append((remove_background(patch, mask), mask, max(mask.shape) / max(h, w)))
        return out

    def _paste(self, img, boxes, rng):
        from .synth import bag_mask, thickness, transform

        c = list(self.cutouts)[rng.integers(len(self.cutouts))]
        patch, mask, rel = self.cutouts[c][rng.integers(len(self.cutouts[c]))]
        H, W = img.shape[:2]
        p, m = transform(patch, mask, rng.uniform(0, 360), rel * max(H, W) / max(mask.shape) * rng.uniform(0.7, 1.3),
                         rng.random() < 0.5)
        h, w = m.shape
        if h >= H or w >= W or (m > 0).sum() < 60:
            return img, boxes
        inside = bag_mask(img)
        for _ in range(5):
            x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
            if inside[y:y + h, x:x + w][m > 0].mean() > 0.95:
                break
        else:
            return img, boxes
        p = thickness(p, rng.uniform(0.75, 1.3))
        if cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean() < 8:          # grey scanner: grey item
            p = cv2.cvtColor(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        img = img.copy()
        img[y:y + h, x:x + w] = cv2.multiply(img[y:y + h, x:x + w], p, scale=1 / 255.0)
        ys, xs = np.where(m > 0)
        new = [INDEX[c], (x + xs.min()) / W, (y + ys.min()) / H, (x + xs.max() + 1) / W, (y + ys.max() + 1) / H]
        return img, np.vstack([boxes, new])

    # ------------------------------------------------ geometry and colour
    def _one(self, i, size, rng, allow_paste=True):
        row = self.rows[i]
        img = read(row)
        boxes = np.array([[INDEX[o["label"]], *o["box"]] for o in row["objects"]], float).reshape(-1, 5)
        if allow_paste and self.cutouts and rng.random() < self.paste_p:
            img, boxes = self._paste(img, boxes, rng)
        h, w = img.shape[:2]
        turn = rng.integers(4) if rng.random() < 0.25 else 0
        r = min(size / h, size / w) if turn % 2 == 0 else min(size / w, size / h)
        s = r * rng.uniform(0.7, 1.5)
        a = np.radians(turn * 90 + rng.uniform(-6, 6))
        fx, fy = (-1 if rng.random() < 0.5 else 1), (-1 if rng.random() < 0.5 else 1)
        A = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([fx, fy])
        t = np.array([size / 2, size / 2]) + rng.uniform(-0.1, 0.1, 2) * size - A @ [w / 2, h / 2]
        out = cv2.warpAffine(img, np.hstack([A, t[:, None]]), (size, size), flags=cv2.INTER_AREA if s < 0.6 else cv2.INTER_LINEAR,
                             borderValue=(255, 255, 255) if rng.random() < 0.5 else (114, 114, 114))
        if len(boxes):
            x1, y1, x2, y2 = (boxes[:, 1:] * [w, h, w, h]).T
            # Use an 8-point oval inside the box: rotated box corners would make boxes too big.
            k = np.linspace(0, 2 * np.pi, 8, endpoint=False)
            px = (x1 + x2)[:, None] / 2 + (x2 - x1)[:, None] / 2 * np.cos(k)
            py = (y1 + y2)[:, None] / 2 + (y2 - y1)[:, None] / 2 * np.sin(k)
            q = np.stack([px, py], -1) @ A.T + t
            b = np.concatenate([q.min(1), q.max(1)], 1)
            full = np.maximum(np.prod(b[:, 2:] - b[:, :2], 1), 1e-6)
            b = b.clip(0, size)
            left = np.prod(b[:, 2:] - b[:, :2], 1)
            ok = (left / full > 0.35) & ((b[:, 2:] - b[:, :2]).min(1) > 3)
            boxes = np.hstack([boxes[:, :1], b / size])[ok]
        return out, boxes

    def __getitem__(self, k):
        cv2.setNumThreads(1)
        rng = np.random.default_rng([self.seed, k])
        i = int(self.order[k])
        src = self.rows[i]["source"]
        if rng.random() < self.mosaic:                          # four bags of the SAME scanner, so the label rule holds
            half, img, parts = self.size // 2, np.empty((self.size, self.size, 3), np.uint8), []
            tiles = [i, *(int(v) for v in rng.choice(self.by_source[src], 3))]
            for q, j in enumerate(tiles):
                im, b = self._one(int(j), half, rng, allow_paste=False)
                oy, ox = divmod(q, 2)
                img[oy * half:(oy + 1) * half, ox * half:(ox + 1) * half] = im
                parts.append(np.hstack([b[:, :1], b[:, 1:] / 2 + np.array([ox, oy, ox, oy]) / 2]))
            boxes = np.vstack(parts)
        else:
            tiles = [i]
            img, boxes = self._one(i, self.size, rng)
        # DvXray says: these bags hold no threat at all. So here every threat class is known, not only the labelled ones.
        clean = src == "dvxray" and not any(self.rows[j]["objects"] for j in tiles)
        img = self._colour(img, rng)
        xywh = np.hstack([(boxes[:, 1:3] + boxes[:, 3:5]) / 2, boxes[:, 3:5] - boxes[:, 1:3]])
        return (torch.from_numpy(img[:, :, ::-1].transpose(2, 0, 1).copy()), torch.from_numpy(boxes[:, 0]).float(),
                torch.from_numpy(xywh).float(), SOURCES.index(src), clean)

    @staticmethod
    def _colour(img, rng):
        """Scanners paint materials in different colours. Shake the colours so the model looks at shape."""
        if rng.random() < 0.15:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        elif rng.random() < 0.7:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            x = np.arange(256)
            hsv = cv2.merge([cv2.LUT(hsv[..., 0], ((x + rng.uniform(-9, 9)) % 180).astype(np.uint8)),
                             cv2.LUT(hsv[..., 1], np.clip(x * rng.uniform(0.4, 1.5), 0, 255).astype(np.uint8)), hsv[..., 2]])
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        if rng.random() < 0.6:                                  # exposure: a power law, like thicker or thinner bags
            img = cv2.LUT(img, (255 * (np.arange(256) / 255) ** rng.uniform(0.65, 1.5)).astype(np.uint8))
        if rng.random() < 0.08:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        if rng.random() < 0.08:
            img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 80))])[1], 1)
        return img


def collate(items):
    x, c, b, s, clean = zip(*items)
    return {"img": torch.stack(x), "cls": torch.cat(c), "bboxes": torch.cat(b),
            "batch_idx": torch.cat([torch.full((len(v),), k, dtype=torch.float32) for k, v in enumerate(c)]),
            "source": torch.tensor(s), "clean": torch.tensor(clean)}


V3, V2 = "data/v3/index.json", "data/multi_index.json"        # version 3, and version 2 for the comparison


def load_index(path=V3, split=None):
    rows = json.loads(open(path).read())
    return rows if split is None else [r for r in rows if r["split"] == split]

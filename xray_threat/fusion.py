"""Join boxes from several views of one bag. NumPy only, so the served model can use it."""
from __future__ import annotations

import numpy as np

from .metrics import iou_matrix

FLIPS = (None, 1, 0)          # as is, left-right, up-down (OpenCV flip codes)


def unflip(boxes, code, w, h):
    b = np.asarray(boxes, float).reshape(-1, 4).copy()
    if code == 1:
        b[:, [0, 2]] = w - b[:, [2, 0]]
    elif code == 0:
        b[:, [1, 3]] = h - b[:, [3, 1]]
    return b


def fuse(views: list[dict], iou_thr=0.55) -> dict:
    """Join boxes of the same class that overlap. Score = sum of the best score in each view / views."""
    rows = [(s, l, np.array(b, float), v) for v, p in enumerate(views)
            for b, s, l in zip(p["boxes"], p["scores"], p["labels"])]
    rows.sort(key=lambda r: -r[0])
    groups = []
    for s, l, b, v in rows:
        best, where = iou_thr, None
        for g in groups:
            if g["label"] == l and v not in g["views"]:
                i = iou_matrix([g["box"]], [b])[0, 0]
                if i >= best:
                    best, where = i, g
        if where is None:
            groups.append({"label": l, "box": b, "sum": b * s, "views": {v: s}})
        else:
            where["views"][v] = s
            where["sum"] = where["sum"] + b * s
            where["box"] = where["sum"] / sum(where["views"].values())
    out = [(sum(g["views"].values()) / len(views), g["label"], g["box"]) for g in groups]
    out.sort(key=lambda r: -r[0])
    return {"boxes": [r[2].round(2).tolist() for r in out], "scores": [round(float(r[0]), 5) for r in out],
            "labels": [r[1] for r in out]}

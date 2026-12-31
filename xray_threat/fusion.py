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


def tidy(items: list[dict]) -> list[dict]:
    """Drop repeat boxes on the same item, so people see one box. The decision is not affected.

    A weaker box goes away if it has the same label and mostly covers a stronger one,
    or if it has another label but almost the same outline.
    """
    kept = []
    for d in items:
        a = d["box"]
        repeat = False
        for k in kept:
            b = k["box"]
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            size = lambda q: max((q[2] - q[0]) * (q[3] - q[1]), 1e-6)
            iou = inter / (size(a) + size(b) - inter)
            inside = inter / min(size(a), size(b))
            repeat |= (inside > 0.7) if d["label"] == k["label"] else iou > 0.7
        if not repeat:
            kept.append(d)
    return kept

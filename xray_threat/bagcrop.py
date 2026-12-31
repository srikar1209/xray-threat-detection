"""Find the bag and cut away empty space (classic image processing, no learning).

Many scans are mostly background. A 416 px model input then shows a tiny bag.
Cutting to the bag first gives every item more pixels for free.
"""
from __future__ import annotations

import cv2
import numpy as np


def bag_window(img: np.ndarray, pad: float = 0.03) -> list[float]:
    """Window around the bag as fractions [x1, y1, x2, y2]. The full image if unsure."""
    h, w = img.shape[:2]
    s = 160 / max(h, w)
    small = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA).astype(np.int16)
    edge = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    empty = np.minimum(np.abs(small - np.median(edge, 0)).max(2), np.abs(small - 255).max(2))   # paper-white or the scanner's own colour
    mask = (empty > 14).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((3, 3), np.uint8)))
    big = [st for st in stats[1:] if st[cv2.CC_STAT_AREA] >= 14 and min(st[2], st[3]) >= 3]       # skip dots and scan lines
    if not big:
        return [0.0, 0.0, 1.0, 1.0]
    H, W = mask.shape
    x1, y1 = min(b[0] for b in big) / W, min(b[1] for b in big) / H
    x2, y2 = max(b[0] + b[2] for b in big) / W, max(b[1] + b[3] for b in big) / H
    if (x2 - x1) * (y2 - y1) < 0.02:
        return [0.0, 0.0, 1.0, 1.0]
    return [round(max(0.0, x1 - pad), 4), round(max(0.0, y1 - pad), 4), round(min(1.0, x2 + pad), 4), round(min(1.0, y2 + pad), 4)]


def cut(img: np.ndarray, win) -> np.ndarray:
    h, w = img.shape[:2]
    return img[int(win[1] * h):max(int(win[1] * h) + 8, round(win[3] * h)), int(win[0] * w):max(int(win[0] * w) + 8, round(win[2] * w))]


def to_window(boxes, win):
    """Boxes from full-image fractions to window fractions."""
    b, (x1, y1, x2, y2) = np.asarray(boxes, float).reshape(-1, 4), win
    return (b - [x1, y1, x1, y1]) / [x2 - x1, y2 - y1, x2 - x1, y2 - y1]


def from_window(boxes, win):
    b, (x1, y1, x2, y2) = np.asarray(boxes, float).reshape(-1, 4), win
    return b * [x2 - x1, y2 - y1, x2 - x1, y2 - y1] + [x1, y1, x1, y1]

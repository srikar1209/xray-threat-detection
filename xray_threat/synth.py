"""Physics paste: put a threat into a bag the way an X-ray would show it.

X-rays pass through stacked objects. Beer-Lambert says the light that gets through is
I = I0 * exp(-sum of mu * thickness). So for two stacked objects the transmissions MULTIPLY:

    pixel_of_stack / white = (pixel_of_bag / white) * (pixel_of_threat / white)

A normal copy-paste covers the bag, like a sticker on a photo. That never happens in a real
X-ray. Multiplying keeps the bag visible through the threat.
"""
from __future__ import annotations

import cv2
import numpy as np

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

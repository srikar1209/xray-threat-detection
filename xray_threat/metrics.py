"""Detection metrics, written from scratch so every number can be explained.

`tests/test_metrics.py` checks `average_precision` against pycocotools.

A prediction file is a dict: image id -> {"boxes": [[x1,y1,x2,y2]], "scores": [], "labels": []}
Ground truth is a dict:      image id -> {"boxes": ..., "labels": ...}
"""
from __future__ import annotations

import numpy as np


def iou_matrix(a, b) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def match(preds: dict, gts: dict, label: str, iou_thr: float):
    """Go from the most to the least confident box. The first box on an item is
    a hit (TP). A second box on the same item, or a box on nothing, is a miss (FP)."""
    rows, n_gt = [], 0
    for img, gt in gts.items():
        gt_boxes = [b for b, l in zip(gt["boxes"], gt["labels"]) if l == label]
        n_gt += len(gt_boxes)
        p = preds.get(img)
        if not p:
            continue
        idx = [i for i, l in enumerate(p["labels"]) if l == label]
        idx.sort(key=lambda i: -p["scores"][i])
        used = [False] * len(gt_boxes)
        ious = iou_matrix([p["boxes"][i] for i in idx], gt_boxes) if idx and gt_boxes else None
        for r, i in enumerate(idx):
            hit = False
            if ious is not None:
                free = [(ious[r, g], g) for g in range(len(gt_boxes)) if not used[g] and ious[r, g] >= iou_thr]
                if free:
                    used[max(free)[1]] = True
                    hit = True
            rows.append((p["scores"][i], hit, img))
    rows.sort(key=lambda t: -t[0])
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows], bool), n_gt


def found_images(preds, gts, label, score_thr, iou_thr=0.5) -> np.ndarray:
    """1 or 0 for each image that holds this class: was an item found?"""
    out = []
    for img, gt in gts.items():
        if label in gt["labels"]:
            s, tp, _ = match({img: preds.get(img)}, {img: gt}, label, iou_thr)
            out.append(float(bool(len(s)) and bool((tp & (s >= score_thr)).any())))
    return np.array(out)


def average_precision(preds, gts, label, iou_thr=0.5) -> float:
    """COCO style: precision read at 101 recall points."""
    _, tp, n_gt = match(preds, gts, label, iou_thr)
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    cum = np.cumsum(tp)
    recall = cum / n_gt
    precision = cum / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    at = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in at]))


def recall_at(preds, gts, label, score_thr: float, iou_thr=0.5) -> float:
    s, tp, n = match(preds, gts, label, iou_thr)
    return float(tp[s >= score_thr].sum() / n) if n else float("nan")


def summarize(preds, gts, labels) -> dict:
    ap50 = {c: average_precision(preds, gts, c, 0.5) for c in labels}
    ap = {c: float(np.mean([average_precision(preds, gts, c, t) for t in np.arange(0.5, 1.0, 0.05)]))
          for c in labels}
    return {"mAP50": float(np.mean(list(ap50.values()))), "mAP50_95": float(np.mean(list(ap.values()))),
            "AP50": ap50, "AP50_95": ap}


def threshold_for_fp_rate(preds, gts, labels, fp_per_image: float, iou_thr=0.5) -> float:
    """Lowest score threshold that gives at most `fp_per_image` false boxes per image."""
    fps = []
    for c in labels:
        s, tp, _ = match(preds, gts, c, iou_thr)
        fps += list(s[~tp]) if len(s) else []
    fps = np.sort(fps)[::-1]
    allowed = int(fp_per_image * len(gts))
    return float(np.nextafter(fps[allowed], 1)) if len(fps) > allowed else 0.0


def expected_calibration_error(prob, hit, bins=10) -> float:
    """Average gap between 'how sure' and 'how often right'."""
    prob, hit = np.asarray(prob, float), np.asarray(hit, float)
    which = np.clip((prob * bins).astype(int), 0, bins - 1)
    return float(sum(abs(prob[which == b].mean() - hit[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def bootstrap_diff(values_a: np.ndarray, values_b: np.ndarray, n=2000, seed=0) -> tuple[float, float]:
    """95% interval for mean(a) - mean(b), paired by image."""
    rng = np.random.default_rng(seed)
    d = np.asarray(values_a, float) - np.asarray(values_b, float)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return tuple(np.quantile(means, [0.025, 0.975]).round(4).tolist())

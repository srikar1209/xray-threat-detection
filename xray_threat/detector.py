"""The served model: ONNX detector, second look, calibration, triage. No PyTorch needed."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .fusion import FLIPS, fuse, unflip

COLORS = {"clear": (60, 160, 60), "review": (0, 150, 230), "alarm": (40, 40, 220)}   # BGR


class Detector:
    def __init__(self, onnx_path="models/detector.onnx", triage_path="models/triage.json", threads: int = 0):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), opt, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[2]
        cfg = json.loads(Path(triage_path).read_text())
        self.classes, self.low, self.high = cfg["classes"], cfg["low"], cfg["high"]
        self.ab = np.array([cfg["calibration"][c] for c in self.classes])

    # -------------------------------------------------- picture in, boxes out
    def _prepare(self, bgr):
        h, w = bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        nh, nw = round(h * r), round(w * r)
        top, left = round((self.size - nh) / 2 - 0.1), round((self.size - nw) / 2 - 0.1)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        interp = cv2.INTER_LINEAR
        canvas[top:top + nh, left:left + nw] = cv2.resize(bgr, (nw, nh), interpolation=interp) if r != 1 else bgr
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        return np.ascontiguousarray(x), r, left, top

    def _boxes(self, raw, r, left, top, w, h, min_score, iou=0.6, limit=50):
        p = raw[0].T                                         # rows: cx cy w h, then one score per class
        score, label = p[:, 4:].max(1), p[:, 4:].argmax(1)
        keep = score >= min_score
        p, score, label = p[keep], score[keep], label[keep]
        if len(p) == 0:
            return np.zeros((0, 4)), score, label
        xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                         p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
        shifted = xyxy + label[:, None] * 4096               # NMS inside each class only
        idx = cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in shifted],
                               score.astype(float).tolist(), min_score, iou)
        idx = np.array(idx).flatten()[:limit].astype(int)
        b = (xyxy[idx] - [left, top, left, top]) / r
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        return b, score[idx], label[idx]

    def look(self, bgr: np.ndarray, min_score: float = 0.005) -> dict:
        """One pass. Raw scores."""
        x, r, left, top = self._prepare(bgr)
        raw = self.session.run(None, {self.input: x})[0]
        boxes, score, label = self._boxes(raw, r, left, top, bgr.shape[1], bgr.shape[0], min_score)
        return {"boxes": boxes.tolist(), "scores": score.astype(float).tolist(),
                "labels": [self.classes[int(c)] for c in label]}

    def raw(self, bgr: np.ndarray) -> dict:
        """Look at the bag and at two flipped copies, then average."""
        h, w = bgr.shape[:2]
        views = []
        for code in FLIPS:
            p = self.look(bgr if code is None else cv2.flip(bgr, code))
            views.append({**p, "boxes": unflip(p["boxes"], code, w, h)})
        return fuse(views)

    def __call__(self, bgr: np.ndarray) -> dict:
        p = self.raw(bgr)
        s = np.clip(np.array(p["scores"], float), 1e-5, 1 - 1e-5)
        ab = self.ab[[self.classes.index(c) for c in p["labels"]]].reshape(-1, 2)
        prob = 1 / (1 + np.exp(-(ab[:, 0] * np.log(s / (1 - s)) + ab[:, 1])))
        items = [{"label": p["labels"][i], "probability": round(float(prob[i]), 4),
                  "box": [round(float(v), 1) for v in p["boxes"][i]]} for i in np.argsort(-prob)]
        best = float(prob.max()) if len(prob) else 0.0
        return {"decision": self.decide(best), "detections": tidy([d for d in items if d["probability"] >= self.low])}

    def decide(self, p: float) -> str:
        return "alarm" if p >= self.high else "review" if p >= self.low else "clear"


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


def draw(bgr: np.ndarray, result: dict, limit: int = 5) -> np.ndarray:
    out = bgr.copy()
    color = COLORS[result["decision"]]
    for d in result["detections"][:limit][::-1]:          # the strongest box goes on top
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"{d['label']} {d['probability']:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = max(th + 6, y1)
        cv2.rectangle(out, (x1, y - th - 6), (x1 + tw + 4, y), color, -1)
        cv2.putText(out, text, (x1 + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out

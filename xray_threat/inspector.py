"""The live system, version 3. ONNX only, no PyTorch.

  picture -> known scanner? -> cut to the bag -> detector (3 looks) -> honest scores
          -> exact outline of each item -> clear / review / alarm
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .bagcrop import bag_window, cut, from_window
from .drift import DriftCheck, describe
from .detector import tidy
from .fusion import FLIPS, fuse, unflip

COLORS = {"clear": (60, 160, 60), "review": (0, 150, 230), "alarm": (40, 40, 220)}      # BGR
SEG, PAD = 96, 0.12


class Inspector:
    def __init__(self, folder="models", threads: int = 0, looks: int = 3, detector: str | None = None, config: str = "inspector.json"):
        import onnxruntime as ort

        folder, opt = Path(folder), ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = threads
        cfg = json.loads((folder / config).read_text())
        run = lambda f: ort.InferenceSession(str(folder / f), opt, providers=["CPUExecutionProvider"])
        self.det, self.seg = run(detector or cfg["detector"]), run(cfg["segmenter"])
        self.inp, self.size = self.det.get_inputs()[0].name, self.det.get_inputs()[0].shape[2]
        self.classes, self.threats, self.low, self.high = cfg["classes"], set(cfg["threats"]), cfg["low"], cfg["high"]
        self.ab = np.array([cfg["calibration"][c] for c in self.classes])
        self.drift, self.flips = DriftCheck.from_json(json.loads((folder / cfg["drift"]).read_text())), FLIPS[:looks]
        self.min_score = cfg.get("min_score", 0.005)

    # ------------------------------------------------------------ detector
    def _look(self, img):
        h, w = img.shape[:2]
        r = min(self.size / h, self.size / w)
        nh, nw = round(h * r), round(w * r)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        x = np.full((self.size, self.size, 3), 114, np.uint8)
        x[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        x = np.ascontiguousarray(x[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255
        p = self.det.run(None, {self.inp: x})[0][0].T
        q, c = np.where(p[:, 4:] > self.min_score)
        s, b = p[q, 4 + c], p[q, :4]
        if len(s) == 0:
            return {"boxes": [], "scores": [], "labels": []}
        if len(s) > 1500:
            k = np.argpartition(-s, 1500)[:1500]
            s, b, c = s[k], b[k], c[k]
        xy = np.hstack([b[:, :2] - b[:, 2:] / 2 + c[:, None] * 4096.0, b[:, 2:]])       # NMS inside each class only
        k = np.array(cv2.dnn.NMSBoxes(xy.tolist(), s.astype(float).tolist(), self.min_score, 0.6)).flatten()[:100].astype(int)
        b = np.hstack([b[k, :2] - b[k, 2:] / 2, b[k, :2] + b[k, 2:] / 2])
        b = ((b - [left, top, left, top]) / r / [w, h, w, h]).clip(0, 1)
        return {"boxes": b.tolist(), "scores": s[k].astype(float).tolist(), "labels": [self.classes[i] for i in c[k]]}

    def raw(self, bag):
        """Look at the bag and its mirror images, then average."""
        views = []
        for code in self.flips:
            p = self._look(bag if code is None else cv2.flip(bag, code))
            views.append({**p, "boxes": unflip(p["boxes"], code, 1, 1).tolist() if p["boxes"] else []})
        return fuse_fractions(views) if len(views) > 1 else views[0]

    def calibrate(self, scores, labels):
        s = np.clip(np.array(scores, float), 1e-5, 1 - 1e-5)
        ab = self.ab[[self.classes.index(c) for c in labels]].reshape(-1, 2)
        return 1 / (1 + np.exp(-(ab[:, 0] * np.log(s / (1 - s)) + ab[:, 1])))

    # ------------------------------------------------------------ outline
    def outline(self, img, box):
        """Polygon of the item in pixels of the full picture."""
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        px, py = (x2 - x1) * PAD + 2, (y2 - y1) * PAD + 2
        a, b, c, d = max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(np.ceil(x2 + px))), min(h, int(np.ceil(y2 + py)))
        if c - a < 4 or d - b < 4:
            return []
        x = cv2.resize(img[b:d, a:c], (SEG, SEG), interpolation=cv2.INTER_AREA if max(d - b, c - a) > SEG else cv2.INTER_LINEAR)
        z = self.seg.run(None, {self.seg.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0]
        m = (cv2.resize(z, (c - a, d - b), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
        cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not cs:
            return []
        k = max(cs, key=cv2.contourArea)
        k = cv2.approxPolyDP(k, 0.004 * cv2.arcLength(k, True), True).reshape(-1, 2) + [a, b]
        return k.tolist() if len(k) >= 3 else []

    # ------------------------------------------------------------ everything
    def __call__(self, img: np.ndarray, outlines: bool = True) -> dict:
        h, w = img.shape[:2]
        win = bag_window(img)
        bag = cut(img, win)
        far = float(self.drift.distance(describe(bag))[0])
        p = self.raw(bag)
        prob = self.calibrate(p["scores"], p["labels"]) if p["scores"] else np.zeros(0)
        items = []
        for i in np.argsort(-prob):
            b = from_window(p["boxes"][i], win)[0] * [w, h, w, h]
            items.append({"label": p["labels"][i], "threat": p["labels"][i] in self.threats, "probability": round(float(prob[i]), 4),
                          "box": [round(float(v), 1) for v in b]})
        best = max((d["probability"] for d in items if d["threat"]), default=0.0)
        decision = "alarm" if best >= self.high else "review" if best >= self.low else "clear"
        new = far > self.drift.limit
        if new and decision == "clear":
            decision = "review"                                 # never auto-clear a picture type we do not know
        # Show boxes that are worth a look, and always the one that decided. `items` is sorted, best first.
        why = next((d for d in items if d["threat"]), None) if decision != "clear" and best >= self.low else None
        shown = tidy([d for d in items if d is why or d["probability"] >= (0.10 if d["threat"] else 0.35)])[:12]
        if outlines:
            for d in shown:
                d["outline"] = self.outline(img, d["box"])
        return {"decision": decision, "detections": shown, "unknown_scanner": bool(new),
                "scanner_distance": round(far / self.drift.limit, 3)}


def fuse_fractions(views):
    """fusion.fuse rounds boxes to 2 digits (made for pixels), so work in thousandths."""
    r = fuse([{**v, "boxes": (np.array(v["boxes"]).reshape(-1, 4) * 1000).tolist()} for v in views])
    return {**r, "boxes": (np.array(r["boxes"]).reshape(-1, 4) / 1000).tolist()}


def draw(img, result):
    out = img.copy()
    for d in result["detections"][::-1]:
        color = COLORS[result["decision"]] if d["threat"] else (150, 120, 60)
        if d.get("outline"):
            layer = out.copy()
            cv2.fillPoly(layer, [np.array(d["outline"], np.int32)], color)
            out = cv2.addWeighted(layer, 0.35, out, 0.65, 0)
            cv2.polylines(out, [np.array(d["outline"], np.int32)], True, color, 2, cv2.LINE_AA)
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        s = max(0.45, max(img.shape[:2]) / 1400)
        text = f"{d['label']} {d['probability']:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, 1)
        y = max(th + 6, y1)
        cv2.rectangle(out, (x1, y - th - 6), (x1 + tw + 4, y), color, -1)
        cv2.putText(out, text, (x1 + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 1, cv2.LINE_AA)
    return out

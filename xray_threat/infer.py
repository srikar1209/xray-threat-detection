"""Fast batched prediction for the multi-scanner model (PyTorch side)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor

from .fusion import FLIPS
from .inspector import fuse_fractions
from .loader import letterbox, read
from .taxonomy import CLASSES


def size_of(run, given=None):
    """The picture size this model learned with."""
    return given or json.loads((Path(run) / "info.json").read_text())["imgsz"]


def load_model(path, names=CLASSES):
    m = torch.load(path, map_location="cpu", weights_only=False)["model"].float().eval()
    m.names = dict(enumerate(names))
    try:
        m = m.fuse(verbose=False)
    except Exception:       # already fused
        pass
    return m.to("cuda" if torch.cuda.is_available() else "cpu", memory_format=torch.channels_last)


@torch.no_grad()
def forward(model, x):
    dev = next(model.parameters()).device
    with torch.autocast(dev.type, dtype=torch.bfloat16 if dev.type == "cpu" else torch.float16):
        y = model(x.to(dev, memory_format=torch.channels_last).float() / 255)
    return (y[0] if isinstance(y, (tuple, list)) else y).float()


def decode(y, metas, conf, iou=0.6, limit=100, names=CLASSES):
    """Raw output -> boxes as fractions of the image. NMS inside each class."""
    from torchvision.ops import batched_nms

    out = []
    for p, (r, left, top, w, h) in zip(y.transpose(1, 2), metas):
        q, c = torch.where(p[:, 4:] > conf)
        s = p[q, 4 + c]
        if len(s) > 1500:
            k = s.topk(1500).indices
            q, c, s = q[k], c[k], s[k]
        b = p[q, :4]
        b = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
        k = batched_nms(b, s, c, iou)[:limit]
        b = (b[k] - torch.tensor([left, top, left, top], device=b.device)) / r / torch.tensor([w, h, w, h], device=b.device)
        out.append({"boxes": b.clamp(0, 1).cpu().numpy().round(4).tolist(), "scores": s[k].cpu().numpy().round(5).tolist(),
                    "labels": [names[i] for i in c[k].tolist()]})
    return out


def predict(model, rows, size=640, batch=32, conf=0.005, flips=False, change=None, first=None) -> list[dict]:
    """`change` is an optional function image -> image (used by the robustness test).
    `first` is an optional list. With three looks, the boxes of the first look alone are added to it."""
    out = []
    pool = ThreadPoolExecutor(2)
    for k in range(0, len(rows), batch):
        imgs = list(pool.map(read, rows[k:k + batch]))
        if change:
            imgs = [change(im) for im in imgs]
        views = []
        for code in (FLIPS if flips else (None,)):
            boxed, metas = [], []
            for im in imgs:
                v = im if code is None else im[:, ::-1] if code == 1 else im[::-1]
                sq, r, left, top = letterbox(np.ascontiguousarray(v), size)
                boxed.append(torch.from_numpy(sq[:, :, ::-1].transpose(2, 0, 1).copy()))
                metas.append((r, left, top, im.shape[1], im.shape[0]))
            preds = decode(forward(model, torch.stack(boxed)), metas, conf, names=model.names)
            for p in preds if code is not None else []:
                b = np.array(p["boxes"], float).reshape(-1, 4)
                j = [0, 2] if code == 1 else [1, 3]
                b[:, j] = 1 - b[:, j[::-1]]
                p["boxes"] = b.round(4).tolist()
            views.append(preds)
        if first is not None:
            first += views[0]
        out += [fuse_fractions(list(v)) for v in zip(*views)] if flips else views[0]
    return out

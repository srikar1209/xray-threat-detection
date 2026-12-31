"""From a box to the exact outline: a small U-Net that cuts the item out.

Why not a big segmentation model? Only two of our seven datasets have real outlines
(PIDray and PIXray). The detector already says where the item is, so a small network
can focus on one crop: which pixels are the item? Strong colour changes in training
help it on the other scanners, where we have no outlines to learn from.

Compared with two simple methods: the whole box, and Otsu threshold (dark = item).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .loader import load_index, read

SIZE, PAD = 96, 0.12


class UNet(nn.Module):
    """Down four times, up four times, with shortcuts. 0.9 million weights."""

    def __init__(self, ch=(24, 48, 96, 144), inp=3):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.SiLU(),
                                 nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.SiLU())
        self.down = nn.ModuleList(block(a, b) for a, b in zip((inp, *ch[:-1]), ch))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(ch[:0:-1], ch[-2::-1]))
        self.last = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for k, d in enumerate(self.down):
            x = d(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for u, s in zip(self.up, skips[-2::-1]):
            x = u(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), s], 1))
        return self.last(x)[:, 0]


def window(box, w, h, pad=PAD):
    """Pixel window around a box, a bit bigger than the box."""
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    px, py = (x2 - x1) * pad + 2, (y2 - y1) * pad + 2
    return max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(np.ceil(x2 + px))), min(h, int(np.ceil(y2 + py)))


def draw_mask(polys, w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(p).reshape(-1, 2) * [w, h]).astype(np.int32) for p in polys], 1)
    return m


def crop(img, win, size=SIZE):
    a, b, c, d = win
    return cv2.resize(img[b:d, a:c], (size, size), interpolation=cv2.INTER_AREA if max(d - b, c - a) > size else cv2.INTER_LINEAR)


class Crops(torch.utils.data.Dataset):
    def __init__(self, rows, train, seed=0):
        self.items = [(r, o) for r in rows for o in r["objects"] if o.get("poly")]
        self.train, self.seed, self.epoch = train, seed, 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        r, o = self.items[i]
        img = read(r)
        h, w = img.shape[:2]
        mask, box = draw_mask(o["poly"], w, h), np.array(o["box"])
        if self.train:                                       # shake the box: the detector's box is never perfect
            rng = np.random.default_rng([self.seed, self.epoch, i])
            s = np.array([box[2] - box[0], box[3] - box[1]] * 2)
            box = box + rng.normal(0, 0.06, 4) * s
            box = np.clip([min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])], 0, 1)
        win = window(box, w, h)
        x, y = crop(img, win), crop(mask * 255, win)
        if self.train:
            k = rng.integers(4)
            x, y = np.rot90(x, k), np.rot90(y, k)
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if rng.random() < 0.3:
                x = np.repeat(x.mean(2, keepdims=True), 3, 2)
            elif rng.random() < 0.4:
                x = x[:, :, rng.permutation(3)]              # other scanners use other colours
            x = np.clip(255 * (x / 255.0) ** rng.uniform(0.7, 1.4), 0, 255)
        return torch.from_numpy(np.ascontiguousarray(x, np.float32) / 255).permute(2, 0, 1), torch.from_numpy(np.ascontiguousarray(y, np.float32) / 255)


def mask_iou(a, b):
    a, b = a > 0.5, b > 0.5
    return (a & b).flatten(1).sum(1).float() / (a | b).flatten(1).sum(1).clamp(min=1).float()


def otsu(x):
    out = []
    for im in (x.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8):
        out.append(cv2.threshold(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1])
    return torch.from_numpy(np.stack(out)).float()


def to_onnx(net, path="models/segmenter.onnx"):
    """For the live system. Returns the biggest difference to PyTorch (should be near zero)."""
    import onnxruntime as ort

    net = net.float().to("cpu", memory_format=torch.contiguous_format).eval()
    x = torch.rand(1, 3, SIZE, SIZE)
    torch.onnx.export(net, (x,), str(path), input_names=["crop"], output_names=["mask"], opset_version=17, dynamo=False)
    with torch.no_grad():
        return float(np.abs(ort.InferenceSession(str(path)).run(None, {"crop": x.numpy()})[0] - net(x).numpy()).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/v3/index.json")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", default="runs/v3/segmenter.pt")
    ap.add_argument("--out", default="runs/v3/segmentation.json")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = {s: [r for r in load_index(a.index, s) if any(o.get("poly") for o in r["objects"])] for s in ("train", "val", "test")}
    train, held = Crops(rows["train"], True), {s: Crops(rows[s], False) for s in ("val", "test")}
    net = UNet().to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    total = a.epochs * (len(train) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=total + 1, pct_start=0.15)
    start = time.time()
    amp = dict(dtype=torch.bfloat16 if dev == "cpu" else torch.float16, enabled=dev == "cpu")
    state, first = Path(a.save).with_suffix(".state.pt"), 0
    if state.exists():                                          # continue after a stop
        q = torch.load(state, weights_only=False)
        net.load_state_dict(q["net"]), opt.load_state_dict(q["opt"]), sched.load_state_dict(q["sched"])
        first = q["epoch"]
    for ep in range(first, a.epochs):
        train.epoch = ep
        net.train()
        run = []
        for x, y in torch.utils.data.DataLoader(train, a.batch, shuffle=True, drop_last=True, num_workers=1):
            with torch.autocast(dev, **amp):
                z = net(x.to(dev, memory_format=torch.channels_last))
            z, y = z.float(), y.to(dev)
            p = z.sigmoid()
            dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
            loss = F.binary_cross_entropy_with_logits(z, y) + dice.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run.append(loss.item())
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1}, state)
        print(f"epoch {ep + 1}/{a.epochs} loss {np.mean(run):.3f} {(time.time() - start) / 60:.1f} min", flush=True)
    net.eval()
    rep = {"train_outlines": len(train), "weights_million": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
           "minutes": round((time.time() - start) / 60, 1)}
    for s, ds in held.items():
        got = {k: [] for k in ("whole_box", "otsu", "unet")}
        with torch.no_grad():
            for x, y in torch.utils.data.DataLoader(ds, 64):
                with torch.autocast(dev, **amp):
                    z = net(x.to(dev)).float().cpu()
                inner = torch.zeros_like(y)
                e = int(SIZE * PAD / (1 + 2 * PAD))
                inner[:, e:SIZE - e, e:SIZE - e] = 1
                for k, m in (("whole_box", inner), ("otsu", otsu(x)), ("unet", z.sigmoid())):
                    got[k].append(mask_iou(m, y))
        lab, src = np.array([o["label"] for _, o in ds.items]), np.array([r["source"] for r, _ in ds.items])
        rep[s] = {}
        for k, v in got.items():
            v = torch.cat(v).numpy()
            rep[s][k] = {"mean_iou": round(float(v.mean()), 4), "share_above_0.75": round(float((v > 0.75).mean()), 4)}
            if k == "unet":
                rep[s]["unet_by_scanner"] = {c: round(float(v[src == c].mean()), 4) for c in sorted(set(src))}
                rep[s]["unet_by_class"] = {c: round(float(v[lab == c].mean()), 4) for c in sorted(set(lab)) if (lab == c).sum() >= 10}
    torch.save(net.state_dict(), a.save)
    state.unlink(missing_ok=True)
    rep["onnx_max_difference"] = round(to_onnx(net, Path(a.save).with_suffix(".onnx")), 6)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

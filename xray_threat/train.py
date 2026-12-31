"""Train one detector on all scanners. Own training loop, so every step is visible.

What is special here:
  - partial labels: no "this is background" penalty for a class that the dataset never labelled
  - clean bags: there every threat class is known to be absent, so false alarms are punished
  - never-labelled threats: a small penalty, because they are rare (see make_loss)
  - a time budget: the learning rate reaches its end in time, however fast the machine is
  - stop and continue: a checkpoint every few minutes, and the data order is fixed by the seed
  - bfloat16 on CPU, half precision on GPU
"""
from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .loader import V3, Bags, annotated_mask, collate, load_index, sampling_weights, threat_mask
from .taxonomy import CLASSES


def make_loss(model, partial: bool, clean_rule: bool = True, rare: float = 0.25):
    """The standard YOLO loss, plus a weight on the class part.

    Weight of "there is no such item here":
      1     the dataset labels this class, or the bag is known to be clean
      rare  a threat that this dataset never labels. Such items are rare, so a box is almost always wrong. Without this
            rule, pasted items are the only signal for the class, and the model learns to shout it everywhere.
      0     an everyday item (phone, bottle) that the dataset never labels. It is often really there, so we say nothing.
    """
    from ultralytics.utils.loss import v8DetectionLoss

    class PartialLabelLoss(v8DetectionLoss):
        def __init__(self, m):
            super().__init__(m)
            self.threat = threat_mask().to(self.device).float()
            known = (annotated_mask().to(self.device) > 0).float()
            self.weight = torch.maximum(known, rare * self.threat[None])        # dataset x class
            self.plain, self.bce = self.bce, self.masked
            self.source = self.clean = None

        def masked(self, pred, target):
            loss = self.plain(pred, target)
            if partial:
                w = self.weight[self.source]                                # image x class
                if clean_rule:
                    w = torch.maximum(w, self.clean[:, None].float() * self.threat[None])
                loss = loss * torch.where(target > 0, 1.0, w[:, None])      # a real positive always counts
            return loss

        def __call__(self, preds, batch):
            self.source, self.clean = batch["source"].to(self.device), batch["clean"].to(self.device)
            return super().__call__(preds, batch)

    return PartialLabelLoss(model)


def build(weights: str | None, name="yolo11n"):
    """YOLO11 with our 20 classes. Everything that fits is copied from the COCO weights."""
    from ultralytics.nn.tasks import DetectionModel

    model = DetectionModel(f"{name}.yaml", nc=len(CLASSES), verbose=False)
    model.names = dict(enumerate(CLASSES))
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    if weights:
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        old = (ck["model"] if isinstance(ck, dict) else ck).float().state_dict()
        new = model.state_dict()
        fit = {k: v for k, v in old.items() if k in new and v.shape == new[k].shape}
        model.load_state_dict(fit, strict=False)
        print(f"copied {len(fit)} of {len(new)} weight blocks from {weights}")
    return model


def to32(o):
    if torch.is_tensor(o):
        return o.float()
    if isinstance(o, dict):
        return {k: to32(v) for k, v in o.items()}
    return type(o)(to32(v) for v in o) if isinstance(o, (list, tuple)) else o


def save(path: Path, model, **extra):
    """Weights file that Ultralytics can open too (for export)."""
    m = deepcopy(model).half()
    m.criterion = None
    m.args = {"task": "detect", "imgsz": extra.get("imgsz", 640)}
    tmp = path.with_suffix(".tmp")
    torch.save({"model": m, "train_args": m.args, "epoch": -1, **{k: v for k, v in extra.items() if k != "state"}}, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=V3)
    ap.add_argument("--name", default="main")
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--weights", default="yolo11n.pt", help="starting weights (COCO)")
    ap.add_argument("--sources", nargs="*", help="train on these scanners only")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-partial", action="store_true", help="ablation: treat missing labels as background")
    ap.add_argument("--no-clean-rule", action="store_true", help="ablation: a clean bag says nothing about classes that its dataset does not label")
    ap.add_argument("--rare", type=float, default=0.25, help="penalty weight for a threat that the dataset never labels. 0 = none")
    ap.add_argument("--head-only", action="store_true", help="train only the part that names the items. Fast enough for a CPU")
    ap.add_argument("--paste", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--runs", default="runs/multi")
    ap.add_argument("--minutes", type=float, default=0, help="stop (and save) after this time")
    ap.add_argument("--budget", type=float, default=0, help="minutes for the WHOLE training. The learning rate follows the clock")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = Path(a.runs) / a.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "info.json").exists():
        print("already finished")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [r for r in load_index(a.index, "train") if not a.sources or r["source"] in a.sources]
    order = np.random.default_rng(a.seed).choice(len(rows), a.steps * a.batch, p=sampling_weights(rows))

    model = build(a.weights, a.model).to(dev, memory_format=torch.channels_last).train()
    loss_fn = make_loss(model, partial=not a.no_partial, clean_rule=not a.no_clean_rule, rare=a.rare)
    ema = deepcopy(model).eval().requires_grad_(False)
    decay, plain = [], []
    for n, p in model.named_parameters():
        if n.endswith("dfl.conv.weight") or a.head_only and ".cv3." not in n:
            p.requires_grad_(False)                       # fixed numbers, or not part of this training
        else:
            (decay if p.ndim > 1 else plain).append(p)
    if a.head_only:
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()                                  # keep the statistics of the long training
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 5e-4}, {"params": plain, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.999))
    warm = min(500, a.steps // 10)

    def progress():
        """0 at the start, 1 at the end: by steps or by the clock, whichever is further."""
        p = (step - warm) / max(1, a.steps - warm)
        if a.budget:
            p = max(p, (spent + time.time() - start) / 60 / a.budget)
        return min(max(p, 0.0), 1.0)

    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    step, spent, log = 0, 0.0, []
    if (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step, spent, log = st["step"], st["spent"], st["log"]
        print("continue from step", step, flush=True)

    def checkpoint():
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "spent": spent + time.time() - start, "log": log}, out / "state.tmp")
        (out / "state.tmp").replace(out / "state.pt")
        save(out / "last.pt", ema, imgsz=a.imgsz)

    data = Bags(rows, order[step * a.batch:], a.imgsz, a.seed, paste=a.paste)
    data.seed = a.seed * 1_000_003 + step                 # new random numbers after a restart, never a repeat
    loader = torch.utils.data.DataLoader(data, a.batch, shuffle=False, num_workers=a.workers, collate_fn=collate,
                                         drop_last=True, pin_memory=dev == "cuda", prefetch_factor=4 if a.workers else None)
    start, avg = time.time(), None
    names = [n for n, v in model.state_dict().items() if v.dtype.is_floating_point]
    pairs = [[d[n] for n in names] for d in (ema.state_dict(), model.state_dict())]
    for batch in loader:
        done = progress()
        for g in opt.param_groups:
            g["lr"] = a.lr * ((step + 1) / warm if step < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done)))
        x = batch["img"].to(dev, non_blocking=True).to(memory_format=torch.channels_last).float() / 255
        with torch.autocast(dev, dtype=torch.bfloat16 if dev == "cpu" else torch.float16):
            preds = model(x)
        loss, parts = loss_fn(to32(preds), batch)
        loss = loss.sum()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        d = 0.9998 * (1 - math.exp(-step / 1500))
        with torch.no_grad():
            torch._foreach_mul_(pairs[0], d)
            torch._foreach_add_(pairs[0], pairs[1], alpha=1 - d)
        now = np.array([float(v) for v in parts.values()])
        avg = now if avg is None else 0.98 * avg + 0.02 * now
        if step % 50 == 0:
            log.append([step, *avg.round(4).tolist()])
            print(f"step {step}/{a.steps} box {avg[0]:.3f} cls {avg[1]:.3f} dfl {avg[2]:.3f} "
                  f"{(time.time() - start) / 60:.1f} min", flush=True)
        over = a.budget and done >= 1
        if step % 500 == 0 or step == a.steps or over:
            checkpoint()
        if over:
            break
        if a.minutes and (time.time() - start) / 60 > a.minutes and step < a.steps:
            checkpoint()
            print("time is up, saved at step", step, flush=True)
            return
    (out / "info.json").write_text(json.dumps(
        {"name": a.name, "model": a.model, "imgsz": a.imgsz, "steps": step, "batch": a.batch, "seed": a.seed,
         "train_images": len(rows), "different_images_used": int(len(set(order[:step * a.batch].tolist()))), "samples": step * a.batch,
         "sources": a.sources or "all", "partial_labels": not a.no_partial, "clean_rule": not a.no_clean_rule, "rare_weight": a.rare, "started_from": a.weights, "head_only": a.head_only, "device": dev,
         "minutes": round((spent + time.time() - start) / 60, 1), "loss": log[-1] if log else None}, indent=1))
    (out / "log.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()

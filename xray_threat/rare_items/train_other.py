"""Two more detector families, so YOLO is compared with something.

  frcnn   Faster R-CNN, MobileNetV3 backbone  (two-stage)
  rtdetr  RT-DETR, ResNet-18 backbone         (transformer, no NMS)

Both start from COCO weights and train on the same image list as a YOLO arm.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from . import CLASSES, CPU_CONFIG
from .train_yolo import build_list

RTDETR = "PekingU/rtdetr_r18vd_coco_o365"


class Boxes(torch.utils.data.Dataset):
    """Images with YOLO labels. Resizes to a square and flips at random when training."""

    def __init__(self, paths, size, train, seed=0):
        self.paths, self.size, self.train = paths, size, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = Path(self.paths[i])
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        text = (path.parent.parent / "labels" / f"{path.stem}.txt").read_text().split()
        lab = np.array(text, np.float32).reshape(-1, 5)
        if self.train:
            if self.rng.random() < 0.5:
                img, lab[:, 1] = img[:, ::-1], 1 - lab[:, 1]
            if self.rng.random() < 0.5:
                img, lab[:, 2] = img[::-1], 1 - lab[:, 2]
            gain = self.rng.uniform(0.85, 1.15)
            img = np.clip(img * gain, 0, 255).astype(np.uint8)
        x = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255
        return x, torch.from_numpy(lab[:, 0]).long(), torch.from_numpy(lab[:, 1:]), (w, h)


def collate(batch):
    return list(zip(*batch))


def freeze_batch_norm(module: torch.nn.Module) -> None:
    """Swap BatchNorm for FrozenBatchNorm.

    torchvision does this only when it loads the weights itself. With local weights
    the layers stay trainable, small batches overwrite their statistics, and the
    COCO features are lost (test mAP@50 fell to 4%).
    """
    from torchvision.ops import FrozenBatchNorm2d

    for name, child in module.named_children():
        if isinstance(child, torch.nn.BatchNorm2d):
            new = FrozenBatchNorm2d(child.num_features, eps=child.eps)
            new.load_state_dict({k: v for k, v in child.state_dict().items() if k != "num_batches_tracked"})
            setattr(module, name, new)
        else:
            freeze_batch_norm(child)


def build(name: str, init: str | None):
    if name == "rtdetr":
        from transformers import RTDetrConfig, RTDetrForObjectDetection
        conf = RTDetrConfig.from_pretrained(RTDETR)
        conf.id2label = dict(enumerate(CLASSES))
        conf.label2id = {c: i for i, c in enumerate(CLASSES)}
        model = RTDetrForObjectDetection.from_pretrained(RTDETR, config=conf, ignore_mismatched_sizes=True)
        # The class heads are new. Start them at "1% sure", or the first loss is huge.
        for n, m in model.named_modules():
            if isinstance(m, torch.nn.Linear) and m.out_features == len(CLASSES):
                torch.nn.init.constant_(m.bias, -math.log(99))
        return model
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn as make
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    if init:
        model = make(weights=None, weights_backbone=None, trainable_backbone_layers=6)
        model.load_state_dict(torch.load(init, weights_only=True))
        freeze_batch_norm(model)
    else:
        model = make(weights="DEFAULT", trainable_backbone_layers=6)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, len(CLASSES) + 1)
    model.roi_heads.fg_bg_sampler.batch_size_per_image = 128     # one item per bag, 512 is waste
    return model


def loss_of(name, model, xs, cls, boxes, size, device):
    if name == "rtdetr":
        labels = [{"class_labels": c.to(device), "boxes": b.to(device)} for c, b in zip(cls, boxes)]
        return model(pixel_values=torch.stack(xs).to(device), labels=labels).loss
    targets = []
    for c, b in zip(cls, boxes):
        xy, wh = b[:, :2], b[:, 2:]
        targets.append({"boxes": (torch.cat([xy - wh / 2, xy + wh / 2], 1) * size).to(device),
                        "labels": (c + 1).to(device)})
    return sum(model([x.to(device) for x in xs], targets).values())


@torch.no_grad()
def predict(name, model, paths, size, device, batch=16) -> list[dict]:
    model.eval()
    if name == "frcnn":
        model.roi_heads.score_thresh = 0.001
    ds, out = Boxes(paths, size, False), []
    for k in range(0, len(ds), batch):
        xs, _, _, whs = collate([ds[i] for i in range(k, min(k + batch, len(ds)))])
        if name == "rtdetr":
            o = model(pixel_values=torch.stack(xs).to(device))
            prob = o.logits.float().sigmoid()
            score, idx = prob.flatten(1).topk(100, dim=1)
            q, c = idx // prob.shape[2], idx % prob.shape[2]
            bx = o.pred_boxes.float().gather(1, q[..., None].expand(-1, -1, 4))
            bx = torch.cat([bx[..., :2] - bx[..., 2:] / 2, bx[..., :2] + bx[..., 2:] / 2], -1)
            res = [(bx[i], score[i], c[i]) for i in range(len(xs))]
        else:
            res = [(r["boxes"] / size, r["scores"], r["labels"] - 1) for r in model([x.to(device) for x in xs])]
        for (b, s, c), (w, h) in zip(res, whs):
            b = b.cpu() * torch.tensor([w, h, w, h])
            out.append({"boxes": b.numpy().round(2).tolist(), "scores": s.cpu().numpy().round(5).tolist(),
                        "labels": [CLASSES[int(j)] for j in c]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["frcnn", "rtdetr"], required=True)
    ap.add_argument("--config", default=CPU_CONFIG)
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--arm", default="physics")
    ap.add_argument("--init", help="local COCO weights for frcnn")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    cfg = yaml.safe_load(open(a.config))
    size, work = cfg["train"]["imgsz"], Path(a.work)
    steps = a.steps or cfg["train"]["steps"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = build_list(work, a.arm, cfg["synth"]["per_rare_class"])
    model = build(a.model, a.init).to(device).train()

    slow = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    fast = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]
    lr = 1e-4
    opt = torch.optim.AdamW([{"params": slow, "lr": lr / 5}, {"params": fast, "lr": lr}], weight_decay=1e-4)
    warm = min(100, steps // 5 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / steps))))

    loader = torch.utils.data.DataLoader(Boxes(paths, size, True, a.seed), a.batch, shuffle=True,
                                         drop_last=True, collate_fn=collate)
    out = Path(a.runs) / f"{a.model}_{a.arm}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    done, start, avg = 0, time.time(), None
    while done < steps:
        for xs, cls, boxes, _ in loader:
            with torch.autocast(device, dtype=torch.bfloat16 if device == "cpu" else torch.float16,
                                enabled=device == "cpu"):
                loss = loss_of(a.model, model, xs, cls, boxes, size, device)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1 if a.model == "rtdetr" else 5.0)
            opt.step()
            sched.step()
            done += 1
            avg = loss.item() if avg is None else 0.95 * avg + 0.05 * loss.item()
            if done % 25 == 0:
                print(f"step {done}/{steps} loss {avg:.3f} {time.time() - start:.0f}s", flush=True)
            if done >= steps:
                break
    torch.save(model.state_dict(), out / "last.pt")

    splits = json.loads((work / "splits.json").read_text())
    for s in ("val", "test"):
        p = predict(a.model, model, [str(work / s / "images" / f"{i:05d}.png") for i in splits[s]], size, device)
        (out / f"pred_{s}.json").write_text(json.dumps(dict(zip(map(str, splits[s]), p))))
    (out / "info.json").write_text(json.dumps(
        {"model": a.model, "arm": a.arm, "seed": a.seed, "steps": steps, "batch": a.batch, "imgsz": size,
         "minutes": round((time.time() - start) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()

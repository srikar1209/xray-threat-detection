"""Train YOLO11 for one experiment arm.

Arms (all get the same number of optimizer steps, same settings, same seed):
  real        real images only, 50 per rare class
  oversample  the same 50 rare images, repeated to match the synthetic count
  naive       real + sticker-style paste
  physics     real + multiply-blend paste
  diffusion   real + diffusion-made items (needs a GPU, see diffusion.py)

"oversample" is the control that matters. Without it, a gain could come from
simply showing rare classes more often, not from the synthetic images.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
import yaml

from . import CLASSES, CPU_CONFIG, RARE

ARMS = ("real", "oversample", "naive", "physics", "diffusion")


def build_list(work: Path, arm: str, per_rare: int) -> list[str]:
    records = json.loads((work / "records.json").read_text())
    train = json.loads((work / "splits.json").read_text())["train"]
    real = [str((work / "train/images" / f"{i:05d}.png").absolute()) for i in train]
    if arm == "real":
        return real
    if arm == "oversample":
        extra = []
        for c in RARE:
            ids = [i for i in train if records[i]["label"] == c]
            extra += [str((work / "train/images" / f"{ids[k % len(ids)]:05d}.png").absolute())
                      for k in range(per_rare)]
        return real + extra
    return real + sorted(str(p.absolute()) for p in (work / f"syn_{arm}/images").glob("*.png"))


def use_bf16_on_cpu(trainer):
    """CPU speed-up: run the forward pass in bfloat16 (AMX chips are ~2x faster)."""
    model = trainer.model
    forward = model.predict

    def predict(x, *args, **kwargs):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = forward(x, *args, **kwargs)
        def to32(o):
            if torch.is_tensor(o):
                return o.float()
            if isinstance(o, dict):
                return {k: to32(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return type(o)(to32(v) for v in o)
            return o
        return to32(out)

    model.predict = predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CPU_CONFIG)
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0, help="override, for quick tests")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
        os.environ["OMP_NUM_THREADS"] = str(a.threads)
    from ultralytics import YOLO

    cfg = yaml.safe_load(open(a.config))
    t, work = cfg["train"], Path(a.work)
    name = f"yolo_{a.arm}_s{a.seed}"
    out = Path(a.runs) / name
    out.mkdir(parents=True, exist_ok=True)
    images = build_list(work, a.arm, cfg["synth"]["per_rare_class"])
    (out / "train.txt").write_text("\n".join(images))
    data = {"path": str(work.absolute()), "train": str((out / "train.txt").absolute()),
            "val": str((work / "val/images").absolute()), "names": dict(enumerate(CLASSES))}
    (out / "data.yaml").write_text(yaml.safe_dump(data))

    steps = a.steps or t["steps"]
    per_epoch = math.ceil(len(images) / t["batch"])
    epochs = max(1, round(steps / per_epoch))
    cuda = torch.cuda.is_available()
    model = YOLO(t["model"])
    if not cuda:
        model.add_callback("on_train_start", use_bf16_on_cpu)
        if a.threads:    # Ultralytics resets the thread count, so set it again
            model.add_callback("on_train_start", lambda _: torch.set_num_threads(a.threads))
    model.train(
        data=str(out / "data.yaml"), epochs=epochs, imgsz=t["imgsz"], batch=t["batch"],
        project=str(Path(a.runs).absolute()), name=name, exist_ok=True, seed=a.seed,
        device=0 if cuda else "cpu", workers=4 if cuda else 0, cache=False if cuda else "ram",
        optimizer="AdamW", lr0=0.001, lrf=0.05, warmup_epochs=1, cos_lr=True,
        fliplr=0.5, flipud=0.5, degrees=15, scale=0.4, hsv_h=0.01, hsv_s=0.4, hsv_v=0.2,
        close_mosaic=max(1, epochs // 5), val=False, plots=False, save=True, verbose=False,
    )
    (out / "info.json").write_text(json.dumps(
        {"arm": a.arm, "seed": a.seed, "images": len(images), "epochs": epochs,
         "steps": epochs * per_epoch, "imgsz": t["imgsz"], "model": t["model"]}, indent=1))


if __name__ == "__main__":
    main()

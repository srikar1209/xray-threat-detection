"""New threats: can OWLv2 find classes it was never trained on, from words alone?

We test Baton and HandCuffs. YOLO never saw them in training. YOLO is also scored
as a "something is there" detector: does it put any box on the item, with any name?
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..metrics import iou_matrix, summarize
from . import UNSEEN
from .predict import ground_truth, yolo_predict

MODEL = "google/owlv2-base-patch16-ensemble"
PROMPTS = {
    "plain": {"Baton": ["a photo of a baton"], "HandCuffs": ["a photo of handcuffs"]},
    "xray": {"Baton": ["an x-ray image of a police baton", "an x-ray image of a long metal stick"],
             "HandCuffs": ["an x-ray image of handcuffs", "an x-ray image of two metal rings joined by a chain"]},
}


@torch.no_grad()
def owl_predict(paths, prompt_sets, max_boxes=50) -> dict[str, list[dict]]:
    """One pass per image. All prompt sets share the image work, so this is cheap."""
    from torchvision.ops import nms
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    proc = Owlv2Processor.from_pretrained(MODEL)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL).eval()
    owner = [(s, c) for s, classes in prompt_sets.items() for c, words in classes.items() for _ in words]
    texts = [t for classes in prompt_sets.values() for words in classes.values() for t in words]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    out = {s: [] for s in prompt_sets}
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        x = proc(text=[texts], images=img, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=torch.bfloat16 if device == "cpu" else torch.float16):
            o = model(**x)
        prob = o.logits[0].float().sigmoid().cpu()          # boxes x prompts
        b = o.pred_boxes[0].float().cpu()
        side = max(img.size)                                # OWLv2 pads to a square
        xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1) * side
        for name, classes in prompt_sets.items():
            boxes, scores, labels = [], [], []
            for c in classes:
                s = prob[:, [j for j, k in enumerate(owner) if k == (name, c)]].max(1).values
                top = s.topk(300).indices
                keep = top[nms(xyxy[top], s[top], 0.5)][:max_boxes]
                boxes += xyxy[keep].numpy().round(2).tolist()
                scores += s[keep].numpy().round(5).tolist()
                labels += [c] * len(keep)
            out[name].append({"boxes": boxes, "scores": scores, "labels": labels})
        if i % 10 == 0:
            print(i, flush=True)
    return out


def found_top_k(preds, gts, k, by_class: bool) -> dict:
    """Is the item inside the model's k most confident boxes?"""
    res = {c: [] for c in UNSEEN}
    for img, gt in gts.items():
        lab, p = gt["labels"][0], preds[img]
        idx = [i for i in np.argsort(-np.array(p["scores"])) if not by_class or p["labels"][i] == lab][:k]
        ok = bool(idx) and iou_matrix([p["boxes"][i] for i in idx], gt["boxes"][:1]).max() >= 0.5
        res[lab].append(ok)
    return {c: round(float(np.mean(v)), 4) for c, v in res.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", required=True, help="YOLO weights to compare with")
    ap.add_argument("--imgsz", type=int, default=352)
    ap.add_argument("--n", type=int, default=100, help="images per unseen class")
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--out", default="results/rare_items/open_vocab.json")
    a = ap.parse_args()
    work = Path(a.work)
    records = json.loads((work / "records.json").read_text())
    ids = json.loads((work / "splits.json").read_text())["unseen"]
    rng = random.Random(0)
    pick = [i for c in UNSEEN for i in sorted(rng.sample([j for j in ids if records[j]["label"] == c], a.n))]
    gts, paths = ground_truth(records, pick), [records[i]["path"] for i in pick]
    report = {"model": MODEL, "images": len(pick), "owlv2": {}}
    t = time.time()
    preds = owl_predict(paths, PROMPTS)
    report["seconds_per_image"] = round((time.time() - t) / len(pick), 2)
    for name, prompts in PROMPTS.items():
        p = dict(zip(map(str, pick), preds[name]))
        s = summarize(p, gts, UNSEEN)
        report["owlv2"][name] = {
            "prompts": prompts, "AP50": {k: round(v, 4) for k, v in s["AP50"].items()}, "mAP50": round(s["mAP50"], 4),
            "found_in_top1": found_top_k(p, gts, 1, True), "found_in_top5": found_top_k(p, gts, 5, True)}
    y = dict(zip(map(str, pick), yolo_predict(a.yolo, paths, a.imgsz)))
    report["yolo_any_label"] = {"found_in_top1": found_top_k(y, gts, 1, False),
                                "found_in_top5": found_top_k(y, gts, 5, False)}
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

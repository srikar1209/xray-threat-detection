"""Second kind of synthetic data: threats drawn by a diffusion model. Needs a GPU.

Steps
  lora        teach Stable Diffusion 1.5 what an X-ray bag looks like (small LoRA layers)
  controlnet  teach a ControlNet to put the item exactly where a mask says
  generate    take a real training bag, draw a mask, let the model fill it with a threat

The box label comes from the mask, so it is free. Only training images are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from . import RARE
from .data import yolo_line
from .synth import bag_mask, cut_out, transform

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LORA_FILE = "lora.safetensors"
NAMES = {"Gun": "revolver gun", "Bullet": "bullet", "Powerbank": "power bank", "Sprayer": "spray can"}


def prompt_for(label: str) -> str:
    return f"baggage x-ray scan, a {NAMES.get(label, label.lower())} inside a bag, white background"


def square(img, size, fill):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.full((s, s, *img.shape[2:]), fill, np.uint8)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


class Crops(torch.utils.data.Dataset):
    """A random window around each threat, its mask, and a caption."""

    def __init__(self, records, ids, size, seed=0):
        self.items = [records[i] for i in ids]
        # Show rare classes as often as common ones.
        rare = [r for r in self.items if r["label"] in RARE]
        self.items += rare * 3
        self.size, self.rng = size, np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        img = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(np.array(r["objects"][0]["poly"])).astype(np.int32)], 255)
        x1, y1, x2, y2 = r["objects"][0]["box"]
        side = max(x2 - x1, y2 - y1) * self.rng.uniform(1.4, 3.0)
        cx = (x1 + x2) / 2 + self.rng.uniform(-0.15, 0.15) * side
        cy = (y1 + y2) / 2 + self.rng.uniform(-0.15, 0.15) * side
        a, b = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
        c, d = min(img.shape[1], int(cx + side / 2)), min(img.shape[0], int(cy + side / 2))
        img, mask = square(img[b:d, a:c], self.size, 255), square(mask[b:d, a:c], self.size, 0)
        if self.rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        x = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 127.5 - 1
        m = torch.from_numpy(mask.copy())[None].float().div(255).expand(3, -1, -1)
        return x, m, prompt_for(r["label"])


def train(kind: str, base: str, records, ids, out: Path, steps: int, size: int, batch: int, lr: float, lora_dir=None):
    from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    half = torch.float16 if dev == "cuda" else torch.float32
    tok = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", torch_dtype=half).to(dev).requires_grad_(False)
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", torch_dtype=half).to(dev).requires_grad_(False)
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=half).to(dev).requires_grad_(False)
    noise_maker = DDPMScheduler.from_pretrained(base, subfolder="scheduler")
    control = None
    if kind == "lora":
        from peft import LoraConfig
        unet.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
        params = [p for p in unet.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()          # train in full precision, or fp16 updates vanish
    else:
        if lora_dir:
            unet.load_lora_adapter(str(lora_dir), prefix=None, weight_name=LORA_FILE)
            unet.requires_grad_(False)
        control = ControlNetModel.from_unet(
            UNet2DConditionModel.from_pretrained(base, subfolder="unet")).to(dev).train()
        params = list(control.parameters())
        if dev == "cuda":
            control.enable_gradient_checkpointing()
    if dev == "cuda":
        unet.enable_gradient_checkpointing()
    unet.train()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    loader = torch.utils.data.DataLoader(Crops(records, ids, size), batch, shuffle=True, drop_last=True)
    done, avg = 0, None
    while done < steps:
        for x, m, words in loader:
            with torch.no_grad():
                lat = vae.encode(x.to(dev, half)).latent_dist.sample() * vae.config.scaling_factor
                words = [w if torch.rand(1) > 0.1 else "" for w in words]    # needed for guidance later
                ids_ = tok(list(words), padding="max_length", truncation=True, max_length=tok.model_max_length,
                           return_tensors="pt").input_ids.to(dev)
                emb = text(ids_)[0]
            noise = torch.randn_like(lat)
            t = torch.randint(0, noise_maker.config.num_train_timesteps, (len(lat),), device=dev)
            noisy = noise_maker.add_noise(lat, noise, t)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                extra = {}
                if control is not None:
                    down, mid = control(noisy, t, emb, controlnet_cond=m.to(dev), return_dict=False)
                    extra = {"down_block_additional_residuals": down, "mid_block_additional_residual": mid}
                pred = unet(noisy, t, emb, **extra).sample
            loss = F.mse_loss(pred.float(), noise.float())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            done += 1
            avg = loss.item() if avg is None else 0.98 * avg + 0.02 * loss.item()
            if done % 50 == 0 or done == steps:
                print(f"{kind} step {done}/{steps} loss {avg:.4f}", flush=True)
            if done >= steps:
                break
    out.mkdir(parents=True, exist_ok=True)
    unet.save_lora_adapter(str(out), weight_name=LORA_FILE) if kind == "lora" else control.save_pretrained(out)


def generate(base, lora, control_dir, records, ids, out: Path, per_class: int, size: int, seed: int, infer_steps: int):
    from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline, UniPCMultistepScheduler

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    half = torch.float16 if dev == "cuda" else torch.float32
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        base, controlnet=ControlNetModel.from_pretrained(control_dir, torch_dtype=half), torch_dtype=half,
        safety_checker=None, requires_safety_checker=False).to(dev)
    pipe.unet.load_lora_adapter(str(lora), prefix=None, weight_name=LORA_FILE)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    shapes = {c: [] for c in RARE}
    for i in ids:
        r = records[i]
        if r["label"] in RARE:
            img = cv2.imread(r["path"])
            _, m = cut_out(img, r["objects"][0]["poly"])
            shapes[r["label"]].append((m, max(m.shape) / max(img.shape[:2])))
    bags = [i for i in ids if records[i]["label"] not in RARE]
    made = {c: 0 for c in RARE}
    for c in RARE:
        tries = 0
        while made[c] < per_class and tries < per_class * 40:
            tries += 1
            r = records[bags[rng.integers(len(bags))]]
            bag = cv2.cvtColor(cv2.imread(r["path"]), cv2.COLOR_BGR2RGB)
            H, W = bag.shape[:2]
            m0, rel = shapes[c][rng.integers(len(shapes[c]))]
            scale = rel * max(H, W) / max(m0.shape) * rng.uniform(0.8, 1.2)
            _, m = transform(np.repeat(m0[..., None], 3, 2), m0, rng.uniform(0, 360), scale, rng.random() < 0.5)
            h, w = m.shape
            if h >= H or w >= W or (m > 0).sum() < 40:
                continue
            x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
            if bag_mask(bag[:, :, ::-1])[y:y + h, x:x + w][m > 0].mean() < 0.95:
                continue
            full = np.zeros((H, W), np.uint8)
            full[y:y + h, x:x + w] = m
            # Work on a square window, so small items get enough pixels.
            side = int(min(max(h, w) * 2.2, max(H, W)))
            a = int(np.clip(x + w // 2 - side // 2, 0, max(0, W - side)))
            b = int(np.clip(y + h // 2 - side // 2, 0, max(0, H - side)))
            win, wm = bag[b:b + side, a:a + side], full[b:b + side, a:a + side]
            hh, ww = win.shape[:2]
            grow = cv2.dilate(wm, np.ones((5, 5), np.uint8))
            res = pipe(prompt=prompt_for(c), image=Image.fromarray(cv2.resize(win, (size, size))),
                       mask_image=Image.fromarray(cv2.resize(grow, (size, size))),
                       control_image=Image.fromarray(np.repeat(cv2.resize(wm, (size, size))[..., None], 3, 2)),
                       num_inference_steps=infer_steps, guidance_scale=6.0, height=size, width=size,
                       generator=torch.Generator(dev).manual_seed(int(rng.integers(1 << 31)))).images[0]
            new = cv2.resize(np.array(res), (ww, hh), interpolation=cv2.INTER_AREA)
            soft = cv2.GaussianBlur(grow, (5, 5), 0)[..., None] / 255.0
            # Beer-Lambert again: adding an item can only make the bag darker.
            mix = np.minimum(win, new) * soft + win * (1 - soft)
            if (win[wm > 0].mean() - mix[wm > 0].mean()) < 20:
                continue                                    # the model drew nothing visible
            bag[b:b + side, a:a + side] = mix.astype(np.uint8)
            name = f"syn_diffusion_{c.lower()}_{made[c]:04d}"
            cv2.imwrite(str(out / "images" / f"{name}.png"), bag[:, :, ::-1])
            ys, xs = np.where(full > 0)
            lines = [yolo_line(o["label"], o["box"], W, H) for o in r["objects"]]
            lines.append(yolo_line(c, [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], W, H))
            (out / "labels" / f"{name}.txt").write_text("\n".join(lines))
            made[c] += 1
    print("made", made)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["lora", "controlnet", "generate"])
    ap.add_argument("--config", default="configs/gpu.yaml")
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--models", default="runs/diffusion")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--per-class", type=int, default=0)
    ap.add_argument("--infer-steps", type=int, default=25)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    torch.manual_seed(cfg["seed"])
    work, models = Path(a.work), Path(a.models)
    records = json.loads((work / "records.json").read_text())
    ids = json.loads((work / "splits.json").read_text())["train"]
    if a.step == "lora":
        train("lora", a.base, records, ids, models / "lora", a.steps or 2000, a.size, a.batch, 1e-4)
    elif a.step == "controlnet":
        train("controlnet", a.base, records, ids, models / "controlnet", a.steps or 4000, a.size, a.batch, 2e-5,
              lora_dir=models / "lora")
    else:
        generate(a.base, models / "lora", models / "controlnet", records, ids, work / "syn_diffusion",
                 a.per_class or cfg["synth"]["per_rare_class"], a.size, cfg["seed"], a.infer_steps)


if __name__ == "__main__":
    main()

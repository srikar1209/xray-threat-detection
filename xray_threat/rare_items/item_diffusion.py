"""A small latent diffusion model from scratch: it draws new guns and bullets. Runs on a CPU.

Idea: diffusion draws the item, physics puts it in the bag. The network never has to
learn what a bag looks like, so it can be small.

Two parts, like Stable Diffusion:
  1. autoencoder : squeezes a picture of 80 x 128 x 4 numbers into a code of 10 x 16 x 8, and back
  2. transformer : learns to clean noisy codes (v-prediction). Start from pure noise, clean
                   it in 50 steps (DDIM), decode it, and you have a new item

The 4 picture channels are blue, green, red and the outline. So every new item brings its
own free label. Fair rule: only the 1,700 training bags of the rare-class study are used
(50 guns, 50 bullets).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from ..synth import cut_out, remove_background
from . import CLASSES, CPU_CONFIG, RARE
from .make_synthetic import generate

H, W = 80, 128                                 # picture
CH, CW, CODE = H // 8, W // 8, 8               # code
SHARE = {"Gun": 0.35, "Bullet": 0.2}           # the rest goes to the 8 common classes: they teach the X-ray look


# ---------------------------------------------------------------- data
def lay_flat(patch, mask, margin=0.92):
    """Turn the item so its long side is horizontal, and fit it into the canvas."""
    pts = cv2.findNonZero(mask)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    if w < h:
        w, h, ang = h, w, ang + 90
    s = min(W * margin / max(w, 1), H * margin / max(h, 1))
    M = cv2.getRotationMatrix2D((cx, cy), ang, s)
    M[:, 2] += np.array([W / 2 - cx, H / 2 - cy])
    how = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    p = cv2.warpAffine(patch, M, (W, H), flags=how, borderValue=(255, 255, 255))
    m = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    return np.dstack([p, m])


def items(records, ids):
    x, y, rel = [], [], []
    for i in ids:
        r = records[i]
        img = cv2.imread(r["path"])
        patch, m = cut_out(img, r["objects"][0]["poly"])
        if (m > 0).sum() < 30:
            continue
        x.append(lay_flat(remove_background(patch, m), m))
        y.append(CLASSES.index(r["label"]))
        rel.append(max(m.shape) / max(img.shape[:2]))
    return np.stack(x), np.array(y), np.array(rel)


def shake(x, rng):
    """Mirror, small turn, small zoom, a little thicker or thinner."""
    if rng.random() < 0.5:
        x = x[:, ::-1]
    if rng.random() < 0.5:
        x = x[::-1]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-8, 8), rng.uniform(0.85, 1.03))
    M[0, 0], M[1, 1] = M[0, 0] * rng.uniform(0.94, 1.06), M[1, 1] * rng.uniform(0.94, 1.06)
    x = np.ascontiguousarray(x)
    p = cv2.warpAffine(x[..., :3], M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)).astype(np.float32)
    m = cv2.warpAffine(x[..., 3], M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0).astype(np.float32)
    p = 255 * (p / 255) ** rng.uniform(0.85, 1.2)
    return np.dstack([p, m]) / 127.5 - 1


# ---------------------------------------------------------------- part 1: autoencoder
class Res(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(8, a), nn.SiLU(), nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1))
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.f(x)


class Autoencoder(nn.Module):
    def __init__(self, ch=(48, 80, 144), code=CODE):
        super().__init__()
        a, b, c = ch
        self.enc = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(16, a, 3, padding=1), Res(a, a), nn.AvgPool2d(2), Res(a, b), nn.AvgPool2d(2), Res(b, c), nn.Conv2d(c, code, 1))
        self.dec = nn.Sequential(nn.Conv2d(code, c, 3, padding=1), Res(c, c), nn.Upsample(scale_factor=2), Res(c, b), nn.Upsample(scale_factor=2), Res(b, a), Res(a, a),
                                 nn.GroupNorm(8, a), nn.SiLU(), nn.Conv2d(a, 16, 3, padding=1), nn.PixelShuffle(2))
        self.register_buffer("mean", torch.zeros(1, code, 1, 1))
        self.register_buffer("std", torch.ones(1, code, 1, 1))

    def encode(self, x):
        return (self.enc(x) - self.mean) / self.std

    def decode(self, z):
        return self.dec(z * self.std + self.mean)


# ---------------------------------------------------------------- part 2: diffusion on the codes
class Layer(nn.Module):
    """Transformer layer. Time and class steer it by scale, shift and gate (adaLN)."""

    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.q, self.o, self.heads = nn.Linear(d, 3 * d), nn.Linear(d, d), heads
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.steer = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.steer.weight)
        nn.init.zeros_(self.steer.bias)

    def forward(self, x, e):
        s1, t1, g1, s2, t2, g2 = self.steer(e)[:, None].chunk(6, -1)
        b, n, d = x.shape
        q, k, v = self.q(self.n1(x) * (1 + s1) + t1).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + g1 * self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + t2)


class Denoiser(nn.Module):
    """Every place in the code looks at every other place, so barrel and grip fit together."""

    def __init__(self, d=192, layers=5, heads=6, classes=len(CLASSES), code=CODE):
        super().__init__()
        self.d, self.classes, self.code = d, classes, code
        self.first, self.place = nn.Linear(4 * code, d), nn.Parameter(torch.randn(1, CH * CW // 4, d) * 0.02)
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.name = nn.Embedding(classes + 1, d)                   # the last one means "any class"
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
        self.steer, self.norm, self.last = nn.Linear(d, 2 * d), nn.LayerNorm(d, elementwise_affine=False), nn.Linear(d, 4 * code)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, z, t, y):
        f = torch.exp(-math.log(1000) * torch.arange(self.d // 2, device=z.device) / (self.d // 2))
        a = t[:, None] * 1000 * f[None]
        e = F.silu(self.time(torch.cat([a.sin(), a.cos()], 1)) + self.name(y))
        x = self.first(F.pixel_unshuffle(z, 2).flatten(2).transpose(1, 2)) + self.place      # one token = 2 x 2 places
        for layer in self.layers:
            x = layer(x, e)
        s, m = self.steer(e)[:, None].chunk(2, -1)
        return F.pixel_shuffle(self.last(self.norm(x) * (1 + s) + m).transpose(1, 2).reshape(len(z), -1, CH // 2, CW // 2), 2)


def mix(t):
    """How much picture (a) and how much noise (s) at time t."""
    return torch.cos(t * math.pi / 2)[:, None, None, None], torch.sin(t * math.pi / 2)[:, None, None, None]


@torch.no_grad()
def sample(ae, net, y, steps=50, guide=1.5, seed=0):
    """DDIM. `guide` pushes the picture towards its class (classifier-free guidance)."""
    g = torch.Generator().manual_seed(seed)
    x, ts = torch.randn(len(y), net.code, CH, CW, generator=g), torch.linspace(0.995, 0, steps + 1)
    anyc = torch.full_like(y, net.classes)
    for a, b in zip(ts[:-1], ts[1:]):
        t = torch.full((len(y),), float(a))
        v = net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, anyc]))
        v = v[len(y):] + guide * (v[:len(y)] - v[len(y):])
        ca, sa = mix(t)
        x0 = ca * x - sa * v
        cb, sb = mix(torch.full((len(y),), float(b)))
        x = cb * x0 + sb * (x - ca * x0) / sa
    return ae.decode(x0).clamp(-1, 1)


# ---------------------------------------------------------------- jobs
def weights_of(y):
    p = np.zeros(len(y))
    for c, n in zip(*np.unique(y, return_counts=True)):
        p[y == c] = SHARE.get(CLASSES[c], (1 - sum(SHARE.values())) / (len(CLASSES) - len(SHARE))) / n
    return p / p.sum()


def to_tensor(pics):
    return torch.from_numpy(np.stack(pics).astype(np.float32)).permute(0, 3, 1, 2)


def train_autoencoder(a, X, p):
    rng, net = np.random.default_rng(0), Autoencoder().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.ae_steps + 1, pct_start=0.1)
    edge = lambda q: (q[..., 1:] - q[..., :-1], q[..., 1:, :] - q[..., :-1, :])
    t0, run = time.time(), []
    for step in range(1, a.ae_steps + 1):
        x = to_tensor([shake(X[k], rng) for k in rng.choice(len(X), 16, p=p)])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z = net.enc(x.contiguous(memory_format=torch.channels_last)).float()
            z = z + 0.08 * z.detach().std() * torch.randn_like(z)          # the decoder must forgive small errors in the code
            out = net.dec(z).float()
        loss = (out - x).abs().mean() + sum((q - r).abs().mean() for q, r in zip(edge(out), edge(x))) + 1e-4 * z.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run.append((out - x).abs().mean().item())
        if step % 100 == 0:
            print(f"autoencoder {step}/{a.ae_steps} error {np.mean(run[-100:]):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
    return net.eval()


def train(a, records, split):
    X, y, _ = items(records, split["train"])
    p, rng = weights_of(y), np.random.default_rng(0)
    torch.manual_seed(0)
    save = Path(a.save)
    if save.with_suffix(".ae.pt").exists():
        ae = Autoencoder()
        ae.load_state_dict(torch.load(save.with_suffix(".ae.pt")))
        ae.eval()
    else:
        ae = train_autoencoder(a, X, p)
    # Codes of many shaken copies, made once. After that the pictures are not needed any more.
    ids = np.concatenate([np.repeat(np.where(y == c)[0], 80 if CLASSES[c] in RARE else 4) for c in np.unique(y)])
    with torch.no_grad():
        if float(ae.std.max()) == 1 and float(ae.std.min()) == 1:
            z = torch.cat([ae.enc(to_tensor([shake(X[k], rng) for k in b])) for b in np.array_split(rng.permutation(ids)[:1500], 30)])
            ae.mean.copy_(z.mean((0, 2, 3), keepdim=True)), ae.std.copy_(z.std((0, 2, 3), keepdim=True))
            torch.save(ae.state_dict(), save.with_suffix(".ae.pt"))
        Z = torch.cat([ae.encode(to_tensor([shake(X[k], rng) for k in b])) for b in np.array_split(ids, len(ids) // 50)])
    Y = y[ids]
    p = torch.from_numpy(weights_of(Y))
    print(len(X), "items,", len(Z), "codes", flush=True)
    net = Denoiser()
    ema, t0, run = deepcopy(net).requires_grad_(False), time.time(), []
    opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=0.01)
    Y = torch.from_numpy(Y)
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = 6e-4 * min(1, step / 300) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        i = torch.multinomial(p, a.batch, replacement=True)
        z, lab = Z[i], torch.where(torch.rand(a.batch) < 0.1, len(CLASSES), Y[i])
        t = ((torch.rand(1) + torch.arange(a.batch) / a.batch) % 1) * 0.995
        eps = torch.randn_like(z)
        ca, sa = mix(t)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            v = net(ca * z + sa * eps, t, lab)
        loss = F.mse_loss(v.float(), ca * eps - sa * z)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        k = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_mul_(list(ema.parameters()), k)
            torch._foreach_add_(list(ema.parameters()), list(net.parameters()), alpha=1 - k)
        run.append(loss.item())
        if step % 500 == 0:
            print(f"diffusion {step}/{a.steps} loss {np.mean(run[-500:]):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
        if step % 1000 == 0 or step == a.steps:
            torch.save(ema.state_dict(), save)


def clean(x):
    """Tensor -> item. Reject pictures without one clear, dark item."""
    out = ((x.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    p, m = out[..., :3].copy(), (out[..., 3] > 127).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(st[1:, 4].argmax())
    if st[k, 4] < 0.06 * H * W or st[k, 4] < 0.85 * m.sum():
        return None
    m = (lab == k).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if p[m > 0].mean() > 150:
        return None
    p[m == 0] = 255
    x1, y1, w, h = st[k, :4]
    return p[y1:y1 + h, x1:x1 + w], m[y1:y1 + h, x1:x1 + w]


def make(a, records, split, cfg):
    ae, net = Autoencoder(), Denoiser()
    ae.load_state_dict(torch.load(Path(a.save).with_suffix(".ae.pt")))
    net.load_state_dict(torch.load(a.save))
    ae.eval(), net.eval()
    X, y, rel = items(records, split["train"])
    Xv, yv, _ = items(records, split["val"])
    rng, bank, rep, raw = np.random.default_rng(1), {}, {"rejected": 0, "copy_test": {}}, {}
    for c in RARE:
        ci, bank[c], raw[c], seed = CLASSES.index(c), [], [], 0
        while len(bank[c]) < cfg["synth"]["per_rare_class"]:
            for x in sample(ae, net, torch.full((25,), ci), a.sample_steps, seed=1000 * ci + seed):
                it = clean(x)
                if it is None:
                    rep["rejected"] += 1
                else:
                    bank[c].append((*it, float(rng.choice(rel[y == ci]))))
                    raw[c].append(((x.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8))
            seed += 1
            print(c, len(bank[c]), "rejected", rep["rejected"], flush=True)
        bank[c], raw[c] = bank[c][:cfg["synth"]["per_rare_class"]], raw[c][:cfg["synth"]["per_rare_class"]]
        # Is it a copy? Closest training item (all mirror images), for new items and for real items it never saw.
        base = X[y == ci]
        base = np.concatenate([base, base[:, ::-1], base[:, :, ::-1], base[:, ::-1, ::-1]])
        near = lambda q: float(np.median((unit(np.stack(q)) @ unit(base).T).max(1)))
        rep["copy_test"][c] = {"new_items": round(near(raw[c]), 4), "real_items_never_seen": round(near(Xv[yv == ci]), 4)}
        np.save(Path(a.work) / f"diffusion_{c}.npy", np.stack(raw[c]))
    out = Path(a.work) / "syn_diffusion"
    rep["paste"] = generate(records, split["train"], out, cfg["synth"]["per_rare_class"], "physics", cfg["seed"], items=bank, tag="diffusion")
    rep["weights_million"] = round(sum(q.numel() for m in (ae, net) for q in m.parameters()) / 1e6, 2)
    Path("results/rare_items/item_diffusion.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def unit(x):
    f = np.stack([cv2.resize(i[..., :3].mean(2).astype(np.float32), (48, 32), interpolation=cv2.INTER_AREA).ravel() for i in x])
    f = f - f.mean(1, keepdims=True)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["train", "make"])
    ap.add_argument("--config", default=CPU_CONFIG)
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--ae-steps", type=int, default=1800)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", default="models/item_diffusion.pt")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    records = json.loads((Path(a.work) / "records.json").read_text())
    split = json.loads((Path(a.work) / "splits.json").read_text())
    if a.job == "train":
        train(a, records, split)
    else:
        make(a, records, split, yaml.safe_load(open(a.config)))


if __name__ == "__main__":
    main()

# Teach Stable Diffusion 1.5 to draw a gun or a bullet inside a real bag. LoRA (style) + ControlNet (where).
# Fair rule: it only sees the 1,700 training bags of the rare-class study (50 guns, 50 bullets).
import json, os, time, sys, cv2, numpy as np, torch, torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "/tmp/c")
from det import cutout, turn, bagmask, R

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
O = "/tmp/c/out/dif"
os.makedirs(O, exist_ok=True)
H = torch.float16
V1C = ["Gun", "Bullet", "Knife", "Wrench", "Pliers", "Scissors", "Hammer", "Sprayer", "Powerbank", "Lighter"]
RARE = ["Gun", "Bullet"]
NM = {"Gun": "revolver gun", "Bullet": "bullet", "Powerbank": "power bank", "Sprayer": "spray can"}
say = lambda c: f"baggage x-ray scan, a {NM.get(c,c.lower())} inside a bag, white background"
rows = [r for r in json.load(open(f"{R}/pidray.json")) if r["v1"]]
assert len(rows) == 1700


def sq(im, z, fill):
    h, w = im.shape[:2]
    s = max(h, w)
    o = np.full((s, s, *im.shape[2:]), fill, np.uint8)
    o[(s - h) // 2 : (s - h) // 2 + h, (s - w) // 2 : (s - w) // 2 + w] = im
    return cv2.resize(o, (z, z), interpolation=cv2.INTER_AREA if s > z else cv2.INTER_CUBIC)


class Crops(torch.utils.data.Dataset):
    def __init__(s, z):
        s.z = z
        ra = [r for r in rows if r["objects"][0]["label"] in RARE]
        s.it = rows + ra * 8

    def __len__(s):
        return len(s.it)

    def __getitem__(s, i):
        g = np.random.default_rng()
        r = s.it[i]
        im = cv2.imread(r["raw"])[:, :, ::-1]
        h, w = im.shape[:2]
        p = np.array(r["objects"][0]["full"]) * [w, h]
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [p.round().astype(np.int32)], 255)
        (x1, y1), (x2, y2) = p.min(0), p.max(0)
        d = max(x2 - x1, y2 - y1) * g.uniform(1.5, 2.8)
        cx, cy = (x1 + x2) / 2 + g.uniform(-0.15, 0.15) * d, (y1 + y2) / 2 + g.uniform(-0.15, 0.15) * d
        a, b, c, e = max(0, int(cx - d / 2)), max(0, int(cy - d / 2)), min(w, int(cx + d / 2)), min(h, int(cy + d / 2))
        im, m = sq(im[b:e, a:c], s.z, 255), sq(m[b:e, a:c], s.z, 0)
        k = g.integers(4)
        im, m = np.rot90(im, k), np.rot90(m, k)
        if g.random() < 0.5:
            im, m = im[:, ::-1], m[:, ::-1]
        return (
            torch.from_numpy(im.copy()).permute(2, 0, 1).float() / 127.5 - 1,
            torch.from_numpy(m.copy())[None].float().div(255).expand(3, -1, -1),
            say(r["objects"][0]["label"]),
        )


def fit(kind, steps, z=384, bs=3, lr=1e-4):
    from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    if os.path.exists(f"{O}/{kind}/done"):
        return
    L = lambda C, n: C.from_pretrained(BASE, subfolder=n, torch_dtype=H).cuda().requires_grad_(False)
    tok = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    txt, vae, un = L(CLIPTextModel, "text_encoder"), L(AutoencoderKL, "vae"), L(UNet2DConditionModel, "unet")
    ns = DDPMScheduler.from_pretrained(BASE, subfolder="scheduler")
    ct = None
    if kind == "lora":
        from peft import LoraConfig

        un.add_adapter(LoraConfig(r=32, lora_alpha=32, target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
        P = [p for p in un.parameters() if p.requires_grad]
        for p in P:
            p.data = p.data.float()
    else:
        un.load_lora_adapter(f"{O}/lora", prefix=None, weight_name="lora.safetensors")
        un.requires_grad_(False)
        ct = ControlNetModel.from_unet(UNet2DConditionModel.from_pretrained(BASE, subfolder="unet")).cuda().train()
        ct.enable_gradient_checkpointing()
        P = list(ct.parameters())
    un.enable_gradient_checkpointing()
    un.train()
    opt = torch.optim.AdamW(P, lr=lr, weight_decay=1e-2)
    sc = torch.amp.GradScaler("cuda")
    st, av, T0 = 0, None, time.time()
    while st < steps:
        for x, m, w in torch.utils.data.DataLoader(Crops(z), bs, shuffle=True, drop_last=True, num_workers=1):
            with torch.no_grad():
                la = vae.encode(x.cuda().to(H)).latent_dist.sample() * vae.config.scaling_factor
                w = [q if torch.rand(1) > 0.1 else "" for q in w]
                em = txt(
                    tok(w, padding="max_length", truncation=True, max_length=77, return_tensors="pt").input_ids.cuda()
                )[0]
            no = torch.randn_like(la)
            t = torch.randint(0, 1000, (len(la),), device="cuda")
            ny = ns.add_noise(la, no, t)
            with torch.autocast("cuda", dtype=H):
                ex = {}
                if ct is not None:
                    d, mi = ct(ny, t, em, controlnet_cond=m.cuda(), return_dict=False)
                    ex = dict(down_block_additional_residuals=d, mid_block_additional_residual=mi)
                pr = un(ny, t, em, **ex).sample
            l = F.mse_loss(pr.float(), no.float())
            opt.zero_grad()
            sc.scale(l).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(P, 1.0)
            sc.step(opt)
            sc.update()
            st += 1
            av = l.item() if av is None else 0.99 * av + 0.01 * l.item()
            if st % 100 == 0:
                print(f"{kind} {st}/{steps} loss {av:.4f} {(time.time()-T0)/60:.1f} min", flush=True)
            if st >= steps:
                break
    os.makedirs(f"{O}/{kind}", exist_ok=True)
    (
        un.save_lora_adapter(f"{O}/lora", weight_name="lora.safetensors")
        if kind == "lora"
        else ct.save_pretrained(f"{O}/controlnet")
    )
    open(f"{O}/{kind}/done", "w").write(f"{steps} steps {(time.time()-T0)/60:.1f} min")


def make(per=150, z=384, n=25, tag="syn"):
    from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline, UniPCMultistepScheduler

    pi = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        BASE,
        controlnet=ControlNetModel.from_pretrained(f"{O}/controlnet", torch_dtype=H),
        torch_dtype=H,
        safety_checker=None,
        requires_safety_checker=False,
    ).to("cuda")
    pi.unet.load_lora_adapter(f"{O}/lora", prefix=None, weight_name="lora.safetensors")
    pi.scheduler = UniPCMultistepScheduler.from_config(pi.scheduler.config)
    pi.set_progress_bar_config(disable=True)
    g = np.random.default_rng(0)
    D = f"{O}/{tag}"
    os.makedirs(D, exist_ok=True)
    sh = {c: [] for c in RARE}
    meta = []
    T0 = time.time()
    for r in rows:
        c = r["objects"][0]["label"]
        if c in RARE:
            im = cv2.imread(r["raw"])
            h, w = im.shape[:2]
            _, m = cutout(im, np.array(r["objects"][0]["full"]) * [w, h])
            sh[c].append((m, max(m.shape) / max(h, w)))
    bags = [r for r in rows if r["objects"][0]["label"] not in RARE]
    rej = 0
    for c in RARE:
        k = t = 0
        while k < per and t < per * 40:
            t += 1
            r = bags[g.integers(len(bags))]
            bag = cv2.imread(r["raw"])[:, :, ::-1].copy()
            Hh, W = bag.shape[:2]
            m0, rel = sh[c][g.integers(len(sh[c]))]
            _, m = turn(
                np.repeat(m0[..., None], 3, 2),
                m0,
                g.uniform(0, 360),
                rel * max(Hh, W) / max(m0.shape) * g.uniform(0.8, 1.2),
                g.random() < 0.5,
            )
            h, w = m.shape
            if h >= Hh or w >= W or (m > 0).sum() < 40:
                continue
            x, y = int(g.integers(0, W - w)), int(g.integers(0, Hh - h))
            if bagmask(bag[:, :, ::-1])[y : y + h, x : x + w][m > 0].mean() < 0.95:
                continue
            fu = np.zeros((Hh, W), np.uint8)
            fu[y : y + h, x : x + w] = m
            s = int(min(max(h, w) * 2.0, min(Hh, W)))
            a, b = int(np.clip(x + w // 2 - s // 2, 0, W - s)), int(np.clip(y + h // 2 - s // 2, 0, Hh - s))
            wi, wm = bag[b : b + s, a : a + s], fu[b : b + s, a : a + s]
            gr = cv2.dilate(wm, np.ones((5, 5), np.uint8))
            rs = lambda q: cv2.resize(q, (z, z), interpolation=cv2.INTER_CUBIC if s < z else cv2.INTER_AREA)
            res = pi(
                prompt=say(c),
                image=Image.fromarray(rs(wi)),
                mask_image=Image.fromarray(rs(gr)),
                control_image=Image.fromarray(np.repeat(rs(wm)[..., None], 3, 2)),
                num_inference_steps=n,
                guidance_scale=5.0,
                height=z,
                width=z,
                strength=1.0,
                generator=torch.Generator("cuda").manual_seed(int(g.integers(1 << 31))),
            ).images[0]
            nw = cv2.resize(np.array(res), (s, s), interpolation=cv2.INTER_AREA)
            so = cv2.GaussianBlur(gr, (5, 5), 0)[..., None] / 255.0
            mx = np.minimum(wi, nw) * so + wi * (1 - so)
            if wi[wm > 0].mean() - mx[wm > 0].mean() < 20:
                rej += 1
                continue
            ys, xs = np.where(fu > 0)
            cv2.imwrite(f"{D}/{c.lower()}_{k:04d}.png", mx.astype(np.uint8)[:, :, ::-1])
            meta.append(
                dict(
                    file=f"{c.lower()}_{k:04d}.png",
                    bag=r["id"],
                    x=a,
                    y=b,
                    label=c,
                    box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                )
            )
            k += 1
            if k % 25 == 0:
                print(c, k, "rejected", rej, round((time.time() - T0) / 60, 1), "min", flush=True)
    json.dump(meta, open(f"{D}/meta.json", "w"))
    print("MAKE DONE", len(meta), "rejected", rej, flush=True)


if __name__ == "__main__":
    a = sys.argv[1]
    if a in ("lora", "controlnet"):
        fit(a, int(sys.argv[2]), lr=1e-4 if a == "lora" else 3e-5)
    else:
        make(int(sys.argv[2]), tag=sys.argv[3] if len(sys.argv) > 3 else "syn")

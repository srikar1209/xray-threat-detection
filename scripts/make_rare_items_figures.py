"""Pictures for the rare items report. Numbers come from results/rare_items/*.json only."""
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, SOFT, MAIN, GREY = "#1b2440", "#6b7285", "#2a5bd7", "#b9bfcc"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY})
NAMES = {"real": "Real only", "oversample": "Real, rare repeated", "naive": "+ sticker paste",
         "physics": "+ physics paste", "diffusion": "+ diffusion", "both": "+ physics + diffusion"}


def rare_chart(d, sd):
    """Rare items found, for every kind of training data. Left: small detector. Right: the test with Stable Diffusion."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, arms, title in zip(axes, (d["arms"], sd["arms"]), ("My small diffusion model (3 seeds)", "Stable Diffusion (5 seeds)")):
        names = [a for a in NAMES if a in arms]
        for y, a in enumerate(names[::-1]):
            v = arms[a]["rare_recall"]
            ax.barh(y, v["mean"], height=0.55, color=MAIN if a == "physics" else GREY)
            ax.plot([v["mean"] - v["std"], v["mean"] + v["std"]], [y, y], color=INK, lw=1.2)
            ax.text(v["mean"] + v["std"] + 0.015, y, f"{v['mean']:.0%}", va="center")
        ax.set_yticks(range(len(names)), [NAMES[a] for a in names[::-1]])
        ax.set_xlim(0, 0.8)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.set_xlabel("Guns and bullets found (line: ± standard deviation)")
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig("images/rare_items.png", dpi=160)


def crop_pair(name):
    """The same paste with both blends, cropped around the item. Also: how different are they?"""
    out = []
    for mode in ("naive", "physics"):
        im = cv2.imread(f"data/work/syn_{mode}/images/syn_{mode}_{name}.png")
        lab = open(f"data/work/syn_{mode}/labels/syn_{mode}_{name}.txt").read().split("\n")[-1].split()
        h, w = im.shape[:2]
        _, cx, cy, bw, bh = map(float, lab)
        s = int(min(max(bw * w, bh * h) * 1.4, h, w))
        x1, y1 = int(np.clip(cx * w - s / 2, 0, w - s)), int(np.clip(cy * h - s / 2, 0, h - s))
        out.append(im[y1:y1 + s, x1:x1 + s])
    return out, cv2.absdiff(*out).mean()


def blend_picture():
    names = [f"gun_{i:04d}" for i in range(150)]
    names.sort(key=lambda n: -crop_pair(n)[1])          # pastes on top of dense items show it best
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
    for k, n in enumerate(names[:2]):
        for j, (im, t) in enumerate(zip(crop_pair(n)[0], ("Sticker paste: covers the bag",
                                                          "Physics paste: bag shows through"))):
            big = cv2.resize(im, (420, 420), interpolation=cv2.INTER_CUBIC)
            ax[2 * k + j].imshow(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
            ax[2 * k + j].set_title(t, fontsize=10, loc="left")
            ax[2 * k + j].axis("off")
    fig.tight_layout()
    fig.savefig("images/blend.png", dpi=130)


if __name__ == "__main__":
    Path("images").mkdir(exist_ok=True)
    rare_chart(*(json.loads(Path(f"results/rare_items/{n}.json").read_text()) for n in ("detection", "stable_diffusion")))
    blend_picture()

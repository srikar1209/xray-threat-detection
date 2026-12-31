"""Make the README pictures from results/*.json and the saved predictions."""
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
         "physics": "+ physics paste", "diffusion": "+ diffusion"}


def arms_chart(d):
    arms = [a for a in NAMES if a in d["arms"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, key, title in zip(axes, ("rare_AP50", "common_AP50"),
                              ("Rare classes: gun, bullet", "Common classes (8)")):
        for y, a in enumerate(arms[::-1]):
            v = d["arms"][a][key]
            ax.barh(y, v["mean"], height=0.55, color=MAIN if a == "physics" else GREY)
            ax.scatter(v["seeds"], [y] * len(v["seeds"]), s=14, color=INK, zorder=3)
            ax.text(max(v["seeds"]) + 0.015, y, f"{v['mean']:.1%}", va="center")
        ax.set_yticks(range(len(arms)), [NAMES[a] for a in arms[::-1]])
        ax.set_xlim(0, 1.05)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.set_xlabel("AP@50 on test (dots are seeds)")
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig("assets/arms.png", dpi=160)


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
    fig.savefig("assets/blend.png", dpi=130)


if __name__ == "__main__":
    Path("assets").mkdir(exist_ok=True)
    arms_chart(json.loads(Path("results/detection.json").read_text()))
    blend_picture()

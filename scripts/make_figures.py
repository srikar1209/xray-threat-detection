"""README pictures for the multi-scanner part. Numbers come from results/*.json only."""
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, SOFT, MAIN, MID, GREY = "#1b2440", "#5b6275", "#1c49b8", "#86a9f0", "#aab1c0"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GREY})
NAME = {"pidray": "PIDray", "sixray": "SIXray", "opixray": "OPIXray", "clcxray": "CLCXray", "dvxray": "DvXray", "hixray": "HiXray"}
R = lambda n: json.loads(Path(f"results/{n}.json").read_text())


def before_after():
    d = R("before_after")
    order = sorted(NAME, key=lambda s: d["v3"][s])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    look = (("v1", GREY, "Version 1: one scanner"), ("v2", MID, "Version 2: six scanners, tiny model"), ("v3", MAIN, "Version 3: seven datasets, bigger model"))
    for y, s in enumerate(order):
        v = [d[k][s] for k, *_ in look]
        ax.plot([min(v), max(v)], [y, y], color=GREY, lw=2, zorder=1)
        for x, (_, c, _) in zip(v, look):
            ax.scatter(x, y, s=90, color=c, edgecolor="white", lw=2, zorder=3)
        ax.text(min(v) - 0.018, y, f"{min(v):.0%}", ha="right", va="center", color=SOFT)
        ax.text(max(v) + 0.018, y, f"{max(v):.0%}", ha="left", va="center", color=INK, weight="bold")
    ax.set_yticks(range(len(order)), [NAME[s] for s in order])
    ax.set_xlim(-0.06, 1.05)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.tick_params(length=0)
    ax.set_xlabel("mAP@50 on the same test bags, classes that all versions know")
    for _, c, t in look:
        ax.scatter([], [], s=70, color=c, label=t)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.1, 1), ncols=3, frameon=False, borderaxespad=0.2, handletextpad=0.2, columnspacing=1.2, fontsize=9.5)
    fig.tight_layout()
    fig.savefig("images/before_after.png", dpi=160)


def robustness():
    d = R("robustness")
    k = sorted(d["damage"], key=lambda n: -np.mean(d["damage"][n]))
    fig, axes = plt.subplots(1, len(k), figsize=(12, 2.5), sharey=True)
    for ax, n in zip(axes, k):
        ax.axhline(d["clean"], color=GREY, lw=1, ls=(0, (4, 3)))
        ax.plot(range(4), [d["clean"], *d["damage"][n]], color=MAIN, lw=2, marker="o", ms=6, mec="white")
        ax.text(3, d["damage"][n][2] - 0.05, f"{d['damage'][n][2]:.0%}", ha="center", va="top")
        ax.set_title({'jpeg': 'JPEG', 'other colours': 'Other colors'}.get(n, n.capitalize()), fontsize=11, loc="left", color=INK)
        ax.set_xticks(range(4), ["clean", "", "", "strong"], fontsize=9)
        ax.set_xlim(-0.4, 3.5)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.tick_params(length=0)
    axes[0].set_ylabel("mAP@50")
    fig.tight_layout()
    fig.savefig("images/robustness.png", dpi=150)


def tile(img, w, h):
    f = min(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    out = np.full((h, w, 3), 255, np.uint8)
    y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def sheet(tiles, titles, cols, path, w=4.0, h=3.0):
    rows = -(-len(tiles) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * w, rows * h))
    for ax, im, t in zip(np.ravel(axes), tiles, titles):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(t, fontsize=11, loc="left", color=INK)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    before_after()
    if Path("results/robustness.json").exists():
        robustness()

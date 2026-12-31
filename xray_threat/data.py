"""Data layer: download PIDray, group repeated scans, build leak-free splits.

Why the splits need care: PIDray scans the same bag many times with small
changes. The file order follows the scan order. A random split puts almost the
same bag in train and in test, and the score looks better than it is. So we
keep neighbours together ("blocks") and also merge blocks that share a
near-duplicate image.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import CLASSES, RARE, UNSEEN

HF = "https://huggingface.co/datasets/Voxel51/PIDray/resolve/main/"


# ---------------------------------------------------------------- download
def download(raw: Path, workers: int = 12) -> None:
    import requests

    raw.mkdir(parents=True, exist_ok=True)
    index = raw / "samples.json"
    if not index.exists():
        index.write_bytes(requests.get(HF + "samples.json", timeout=120).content)
    files = [(s["filepath"], s["metadata"]["size_bytes"])
             for s in json.loads(index.read_text())["samples"]]

    def get(item):
        path, size = item
        out = raw / path
        if out.exists() and out.stat().st_size == size:
            return True
        out.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(10):
            try:
                r = requests.get(HF + path, timeout=60)
                if r.status_code == 200:
                    out.write_bytes(r.content)
                    return True
            except requests.RequestException:
                pass
            time.sleep(3 * (attempt + 1))
        return False

    with ThreadPoolExecutor(workers) as ex:
        ok = sum(ex.map(get, files))
    if ok != len(files):
        raise RuntimeError(f"only {ok} of {len(files)} images downloaded, run again")


def load_records(raw: Path) -> list[dict]:
    """One dict per image, in scan order. Boxes and polygons are in pixels."""
    samples = json.loads((raw / "samples.json").read_text())["samples"]
    samples.sort(key=lambda s: Path(s["filepath"]).name)
    records = []
    for i, s in enumerate(samples):
        w, h = s["metadata"]["width"], s["metadata"]["height"]
        objects = []
        for d, p in zip(s["detections"]["detections"], s["polylines"]["polylines"]):
            x, y, bw, bh = d["bounding_box"]
            objects.append({
                "label": d["label"],
                "box": [x * w, y * h, (x + bw) * w, (y + bh) * h],
                "poly": [[px * w, py * h] for px, py in p["points"][0]],
            })
        records.append({"id": i, "path": str(raw / s["filepath"]), "w": w, "h": h,
                        "objects": objects, "label": objects[0]["label"]})
    return records


# ---------------------------------------------------------------- grouping
def thumbnail_features(records: list[dict], size: int = 24) -> np.ndarray:
    """Tiny grey thumbnails, normalised so a dot product is a correlation."""
    def one(r):
        img = cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()

    with ThreadPoolExecutor(4) as ex:
        f = np.stack(list(ex.map(one, records)))
    f -= f.mean(1, keepdims=True)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-6)


def make_groups(records: list[dict], feats: np.ndarray, block_size: int, dup_similarity: float) -> np.ndarray:
    """Group id for every image. Images in one group must share a split."""
    by_label = defaultdict(list)
    for i, r in enumerate(records):
        by_label[r["label"]].append(i)
    group = np.zeros(len(records), int)
    g = -1
    for label in sorted(by_label):
        last, count = None, 0
        for i in by_label[label]:
            if last is None or i - last > 20 or count >= block_size:
                g, count = g + 1, 0
            group[i] = g
            last, count = i, count + 1

    parent = list(range(g + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for start in range(0, len(feats), 1000):
        sims = feats[start:start + 1000] @ feats.T
        for a, b in zip(*np.where(sims > dup_similarity)):
            ra, rb = find(group[a + start]), find(group[b])
            if ra != rb:
                parent[ra] = rb
    return np.array([find(x) for x in group])


def _pick(groups_left: list[int], size: dict[int, int], need: int, rng) -> list[int]:
    """Pick whole groups that reach `need` images with little waste, from varied places."""
    best = None
    for _ in range(300):
        rng.shuffle(groups_left)
        got, total = [], 0
        for g in groups_left:
            if total >= need:
                break
            got.append(g)
            total += size[g]
        waste = total - need if total >= need else 10 ** 6 - total
        if best is None or waste < best[0]:
            best = (waste, list(got))
        if waste <= 5:
            break
    return best[1]


def make_splits(records: list[dict], groups: np.ndarray, cfg: dict, seed: int) -> dict[str, list[int]]:
    """Give whole groups to train, val or test. A group never sits in two splits."""
    rng = random.Random(seed)
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[int(g)].append(i)
    main = {}
    for g, ids in members.items():
        labels = [records[i]["label"] for i in ids]
        main[g] = max(sorted(set(labels)), key=labels.count)

    split = {"train": [], "val": [], "test": [], "unseen": []}
    for label in CLASSES:
        size = {g: sum(records[i]["label"] == label for i in ids)
                for g, ids in members.items() if main[g] == label}
        left = sorted(size)
        rare = label in RARE
        quotas = ([("train", cfg["train_rare"]), ("val", cfg["val_per_class"]), ("test", None)] if rare else
                  [("val", cfg["val_per_class"]), ("test", cfg["test_common"]), ("train", cfg["train_common"])])
        for s, need in quotas:
            take = list(left) if need is None else _pick(left, size, need, rng)
            left = [g for g in left if g not in take]
            ids = [i for g in take for i in members[g] if records[i]["label"] == label]
            rng.shuffle(ids)
            split[s] += ids if need is None else ids[:need]    # overshoot is dropped, never moved
    # Unseen classes: test only. Skip groups that also hold a training class.
    split["unseen"] = [i for g, ids in members.items() if main[g] in UNSEEN
                       for i in ids if records[i]["label"] in UNSEEN]
    return {s: sorted(ids) for s, ids in split.items()}


# ---------------------------------------------------------------- YOLO files
def yolo_line(label: str, box, w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    return (f"{CLASSES.index(label)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")


def write_images(records, ids, out: Path) -> list[Path]:
    """Link images and write YOLO labels. Returns the image paths."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    paths = []
    for i in ids:
        r = records[i]
        dst = out / "images" / f"{i:05d}.png"
        if not dst.exists():
            dst.symlink_to(Path(r["path"]).resolve())
        lines = [yolo_line(o["label"], o["box"], r["w"], r["h"])
                 for o in r["objects"] if o["label"] in CLASSES]
        (out / "labels" / f"{i:05d}.txt").write_text("\n".join(lines))
        paths.append(dst.absolute())
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cpu.yaml")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/work")
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    raw, out = Path(a.raw), Path(a.out)
    if not a.skip_download:
        download(raw)
    records = load_records(raw)
    feats = thumbnail_features(records)
    groups = make_groups(records, feats, cfg["data"]["block_size"], cfg["data"]["dup_similarity"])
    splits = make_splits(records, groups, cfg["data"], cfg["seed"])

    out.mkdir(parents=True, exist_ok=True)
    (out / "records.json").write_text(json.dumps(records))
    (out / "splits.json").write_text(json.dumps(splits))
    for s, ids in splits.items():
        write_images(records, ids, out / s)

    table = {s: {c: sum(records[i]["label"] == c for i in ids) for c in CLASSES + UNSEEN}
             for s, ids in splits.items()}
    # Leak check: how many test images have a scan neighbour (same class, at most
    # 3 positions away) in train? Compare our split with a plain random split.
    def neighbour_rate(train, test):
        have = {(records[i]["label"], i) for i in train}
        hit = [any((records[i]["label"], i + d) in have for d in (-3, -2, -1, 1, 2, 3)) for i in test]
        return round(float(np.mean(hit)), 4)

    pool = np.random.default_rng(0).permutation(sorted(splits["train"] + splits["test"]))
    n = len(splits["train"])
    near = (feats[splits["test"]] @ feats[splits["train"]].T).max(1)
    info = {"counts": table, "n_groups": int(len(set(groups))),
            "leak_check": {
                "near_duplicates_between_test_and_train": int((near > cfg["data"]["dup_similarity"]).sum()),
                "test_images_with_scan_neighbour_in_train": neighbour_rate(splits["train"], splits["test"]),
                "same_with_a_random_split": neighbour_rate(pool[:n].tolist(), pool[n:].tolist())}}
    (out / "split_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

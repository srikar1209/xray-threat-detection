"""Build one training set from six X-ray datasets.

  1. download each source and shrink the images to 640 px
  2. translate the labels to one list (taxonomy.py)
  3. make honest splits. Three published splits leak:
       DvXray  photographs each bag from two sides and often puts one side in train, one in test
       SIXray  scans the same bag many times in a row, then splits at random
       CLCXray re-scans the same packed bags minutes apart
     We split these by bag, by scan block and by time block. OPIXray and HiXray keep their own split.
  4. cut every scan to the bag (bagcrop.py). Boxes are stored relative to that window
  5. remove copies: a training bag that looks almost the same as a val or test bag is dropped
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .bagcrop import bag_window, to_window
from .taxonomy import ANNOTATED, CLASSES, LABELS, SOURCES

HF = "https://huggingface.co/datasets/FrenchCastle/xray-baggages-customs/resolve/main/"
REMOTE = {"sixray": "sixray_yolo_subset", "opixray": "opixray", "clcxray": "clcxray", "dvxray": "dvxray",
          "hixray": "hixray"}
SIDE = int(os.environ.get("XRAY_SIDE", 640))        # longest side of the stored pictures


# ---------------------------------------------------------------- download
class Polite:
    """Hugging Face allows 3,000 files in 5 minutes for one address. Stay below it, and wait when the server says so."""

    def __init__(self, per_second=9):
        self.gap, self.next, self.lock = 1 / per_second, 0.0, threading.Lock()

    def get(self, url, minutes=45, **kw):
        import requests

        end, why = time.time() + 60 * minutes, ""
        while time.time() < end:
            with self.lock:
                now = time.time()
                at = self.next = max(self.next, now) + self.gap
            time.sleep(max(0, at - now))
            try:
                r = requests.get(url, timeout=60, **kw)
                if r.status_code in (200, 206):
                    return r
                why, hint = r.status_code, re.search(r"t=(\d+)", r.headers.get("RateLimit", ""))
                wait = int(hint.group(1)) + 2 if hint else int(r.headers.get("Retry-After", 20)) if r.headers.get("Retry-After", "20").isdigit() else 20
                if r.status_code in (401, 403, 404):
                    break
                with self.lock:                                     # everybody waits, not only this thread
                    self.next = max(self.next, time.time() + min(wait, 310))
            except requests.RequestException as e:
                why = type(e).__name__
                time.sleep(5)
        raise RuntimeError(f"cannot download {url}: {why}")


WEB = Polite()


def fetch_file(url: str, out: Path, piece=64 << 20, lines=6, slow=2e6) -> Path:
    """Big file in pieces over several connections. A connection that gets slow is closed, and a new one continues at the same place."""
    import requests

    size = int(WEB.get(url, headers={"Range": "bytes=0-0"}).headers["Content-Range"].split("/")[1])
    part = out.with_name(out.name + ".part")                         # the real name appears only when everything is there
    with open(part, "wb") as f:
        f.truncate(size)

    def one(at):
        end = min(at + piece, size)
        for turn in range(40):
            start, t = at, time.time()
            try:
                with WEB.get(url, headers={"Range": f"bytes={at}-{end - 1}"}, stream=True) as r, open(part, "r+b") as f:
                    if r.status_code != 206:
                        raise requests.RequestException("no range")
                    f.seek(at)
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        at += len(chunk)
                        took = time.time() - t
                        if turn < 8 and took > 15 and (at - start) / took < slow:
                            break                                    # slow line: get a new one
                if at == end:
                    return
            except requests.RequestException:
                time.sleep(3)
        raise RuntimeError(f"{url}: piece at {at} does not arrive")

    with ThreadPoolExecutor(lines) as ex:
        list(ex.map(one, range(0, size, piece)))
    part.replace(out)
    return out


def fetch_zip(name: str, folder: Path) -> Path:
    return fetch_file(HF + f"images_{name}.zip", folder / f"{name}.zip")


def _shrink(job):
    zip_path, files = job
    cv2.setNumThreads(1)
    z = zipfile.ZipFile(zip_path)
    for name, out in files:
        if Path(out).exists():
            continue
        img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
        s = SIDE / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def pair_id(name: str) -> str:
    """DvXray takes two pictures of each bag: P0001_OL and P0001_SD."""
    return re.sub(r"_(OL|SD)\.", ".", name)


def choose(source: str, images: list[dict], anns: dict, rng) -> list[dict]:
    if source == "dvxray":              # every bag with a threat, plus 5,000 clean bags, always both views
        threat = {pair_id(i["file_name"]) for i in images if i["id"] in anns}
        clean = sorted({pair_id(i["file_name"]) for i in images} - threat)
        keep = threat | set(rng.sample(clean, 5000))
        return [i for i in images if pair_id(i["file_name"]) in keep]
    if source == "hixray":              # 45,000 bags, mostly phones: all rarer items, then a sample
        rare = {k for k, v in anns.items() if any(a["attributes"]["original_label"] in ("Nonmetallic_Lighter", "Water") for a in v)}
        train = [i for i in images if i["split"] == "train"]
        a, b = [i for i in train if i["id"] in rare], [i for i in train if i["id"] not in rare]
        return a + rng.sample(b, max(0, 11000 - len(a))) + rng.sample([i for i in images if i["split"] == "test"], 2000)
    return images


def download(raw: Path) -> None:
    import requests

    raw.mkdir(parents=True, exist_ok=True)
    for source, name in REMOTE.items():
        if (raw / f"{name}.json").exists() and not (raw / f"{name}.zip").exists():
            continue
        coco = requests.get(HF + f"annotations/{name}_coco.json", timeout=300).json()
        anns = defaultdict(list)
        for a in coco["annotations"]:
            anns[a["image_id"]].append(a)
        images = choose(source, coco["images"], anns, random.Random(0))
        (raw / name).mkdir(exist_ok=True)
        rows, files = [], []
        for i in images:
            out = str(raw / name / f"{i['id']:07d}.jpg")
            files.append((i["file_name"], out))
            rows.append({"path": out, "source": name, "split": i["split"], "file": i["file_name"],
                         "w": i["width"], "h": i["height"], "objects": [
                             {"label": a["attributes"]["original_label"],
                              "box": [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]} for a in anns.get(i["id"], [])]})
        z = fetch_zip(name, raw)
        with ProcessPoolExecutor() as ex:
            list(ex.map(_shrink, [(z, files[k::32]) for k in range(32)]))
        (raw / f"{name}.json").write_text(json.dumps(rows))
        z.unlink()
        print(name, len(rows), "images", flush=True)


# ---------------------------------------------------------------- one format
def load_source(source: str, raw: Path) -> list[dict]:
    """Rows with boxes as fractions of the image (0 to 1), so image size does not matter."""
    out = []
    for r in json.loads((raw / f"{REMOTE[source]}.json").read_text()):
        w, h = r["w"], r["h"]
        objs = []
        for o in r["objects"]:
            x1, y1, x2, y2 = o["box"]
            box = [max(0, x1 / w), max(0, y1 / h), min(1, x2 / w), min(1, y2 / h)]
            if box[2] - box[0] < 0.004 or box[3] - box[1] < 0.004:
                continue                                       # broken or invisible box
            item = {"label": LABELS[source][o["label"]], "box": [round(v, 5) for v in box]}
            objs.append(item)
        stem = Path(r["file"]).name
        group = {"sixray": stem.split("_jpg")[0], "dvxray": pair_id(stem)}.get(source, stem)
        out.append({"path": r["path"], "source": source, "split": r["split"], "group": group, "name": stem,
                    "objects": objs, "aspect": round(w / h, 4)})
    return out


def block_of(source: str, group: str) -> str | None:
    """Bags in one block were scanned close together. A block never sits in two splits."""
    n = re.search(r"\d+", group)
    if source == "sixray":
        return f"{int(n.group()) // 25}"
    if source == "dvxray":
        return f"{group[0]}{int(n.group()) // 10}"
    if source == "clcxray":                                    # names are clock times: 19_36_53_500
        t = re.match(r"(\d+)_(\d+)_", group)
        return f"{t.group(1)}{int(t.group(2)) // 10}" if t else group
    return None


def resplit(rows: list[dict], source: str, val=0.08, test=0.12) -> list[dict]:
    blocks = defaultdict(list)
    for r in rows:
        blocks[block_of(source, r["group"])].append(r)
    names = sorted(blocks)
    random.Random(0).shuffle(names)
    if source == "sixray":
        val, test = 0.10, 0.18
    goal, got, out = {"val": val * len(rows), "test": test * len(rows)}, Counter(), []
    for b in names:
        s = next((k for k in ("test", "val") if got[k] < goal[k]), "train")
        got[s] += len(blocks[b])
        for r in blocks[b]:
            # SIXray "train" files are noisy, rotated copies. Test only on the clean originals.
            if source == "sixray" and s != "train" and r["split"] == "train":
                continue
            out.append({**r, "split": s})
    return out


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


def load_pidray(work: Path) -> list[dict]:
    """PIDray keeps the scan-order split of the rare-class study, now with batons and handcuffs."""

    records = json.loads((work / "records.json").read_text())
    old = json.loads((work / "splits.json").read_text())
    groups = make_groups(records, thumbnail_features(records), 25, 0.95)
    split_of = {}
    for s in ("val", "test"):
        for i in old[s]:
            split_of[int(groups[i])] = s
    fresh = sorted({int(groups[i]) for i in old["unseen"]} - set(split_of))
    random.Random(0).shuffle(fresh)
    for k, g in enumerate(fresh):                              # 1 of 10 to val, 2 of 10 to test
        split_of[g] = "val" if k % 10 == 0 else "test" if k % 10 in (1, 2) else "train"
    in_test = {s: set(old[s]) for s in ("val", "test")}
    # The rare-class study kept almost all guns and bullets for testing. Give half of them back to training.
    rare = defaultdict(list)
    for i in old["test"]:
        if records[i]["label"] in ("Gun", "Bullet"):
            rare[records[i]["label"]].append(int(groups[i]))
    for label, g in sorted(rare.items()):
        g = sorted(set(g))
        random.Random(1).shuffle(g)
        for x in g[: len(g) // 2]:
            split_of[x] = "train"
    out = []
    for i, r in enumerate(records):
        s = split_of.get(int(groups[i]), "train")
        if s != "train" and int(groups[i]) not in fresh and i not in in_test[s]:
            continue                                           # same scan session as a test bag: leave it out
        w, h = r["w"], r["h"]
        out.append({"path": r["path"], "source": "pidray", "split": s, "group": f"g{groups[i]}", "name": f"{i:05d}",
                    "aspect": round(w / h, 4), "objects": [
                        {"label": LABELS["pidray"][o["label"]],
                         "box": [round(o["box"][0] / w, 5), round(o["box"][1] / h, 5), round(o["box"][2] / w, 5), round(o["box"][3] / h, 5)],
                         "poly": [[round(v / d, 5) for p in o["poly"] for v, d in zip(p, (w, h))]]} for o in r["objects"]]})
    return out


def _thumb(path):
    cv2.setNumThreads(1)
    img = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return cv2.resize(img, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def _window(path):
    cv2.setNumThreads(1)
    return bag_window(cv2.imread(path))


def cut_to_bag(rows):
    with ProcessPoolExecutor() as ex:
        windows = list(ex.map(_window, [r["path"] for r in rows], chunksize=200))
    for r, win in zip(rows, windows):
        r["crop"] = win
        r["aspect"] = round(r["aspect"] * (win[2] - win[0]) / (win[3] - win[1]), 4)
        for o in r["objects"]:
            o["box"] = to_window(o["box"], win)[0].clip(0, 1).round(5).tolist()
            if "poly" in o:
                o["poly"] = [[round(v, 5) for q in np.array(p).reshape(-1, 2) for v in to_window([*q, *q], win)[0][:2].tolist()] for p in o["poly"]]


def thumbs(paths):
    with ProcessPoolExecutor() as ex:
        f = np.stack(list(ex.map(_thumb, paths, chunksize=200)))
    f -= f.mean(1, keepdims=True)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-6)


def drop_copies(rows: list[dict], feats: np.ndarray, limit: float = 0.95):
    """Remove training bags that repeat a val or test bag of the same source. Also keep one of each augmented copy."""
    keep, report = np.ones(len(rows), bool), defaultdict(Counter)
    src = np.array([r["source"] for r in rows])
    spl = np.array([r["split"] for r in rows])
    seen = set()
    for i, r in enumerate(rows):
        if r["source"] == "sixray" and r["split"] == "train":
            if r["group"] in seen:
                keep[i] = False
                report[r["source"]]["augmented_copy"] += 1
            seen.add(r["group"])
    for s in SOURCES:
        tr = np.where((src == s) & (spl == "train") & keep)[0]
        ho = np.where((src == s) & (spl != "train"))[0]
        if len(tr) == 0 or len(ho) == 0:
            continue
        near = np.concatenate([(feats[tr[k:k + 2000]] @ feats[ho].T).max(1) for k in range(0, len(tr), 2000)])
        bad = tr[near > limit]
        if s == "dvxray":                                      # drop both views of the bag
            groups = {rows[i]["group"] for i in bad}
            bad = np.array([i for i in tr if rows[i]["group"] in groups], int)
        keep[bad] = False
        report[s]["near_copy_of_val_or_test"] += len(bad)
    return [r for r, k in zip(rows, keep) if k], feats[keep], {k: dict(v) for k, v in report.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/multi")
    ap.add_argument("--pidray", default="data/work", help="output of xray_threat.rare_items.data")
    ap.add_argument("--out", default="data/multi_index.json")
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()
    raw = Path(a.raw)
    if not a.skip_download:
        download(raw)
    rng, rows = random.Random(0), load_pidray(Path(a.pidray))
    for s in REMOTE:
        part = load_source(s, raw)
        if s in ("sixray", "clcxray", "dvxray"):
            part = resplit(part, s)
        if not any(r["split"] == "val" for r in part):         # no val split published: take 600 bags from train
            train = [r for r in part if r["split"] == "train"]
            for r in rng.sample(train, 600):
                r["split"] = "val"
        rows += part
    views = defaultdict(set)
    for r in rows:
        views[(r["source"], r["group"])].add(r["split"])
    crossing = sum(len(v) > 1 for v in views.values())
    assert crossing == 0, "a bag sits in two splits"
    feats = thumbs([r["path"] for r in rows])
    rows, feats, dropped = drop_copies(rows, feats)
    cut_to_bag(rows)
    Path(a.out).write_text(json.dumps(rows))
    np.save(Path(a.out).with_suffix(".npy"), feats.astype(np.float16))

    table = {s: {sp: sum(r["source"] == s and r["split"] == sp for r in rows) for sp in ("train", "val", "test")} for s in SOURCES}
    boxes = Counter(o["label"] for r in rows if r["split"] == "train" for o in r["objects"])
    info = {"images": table, "total": {sp: sum(t[sp] for t in table.values()) for sp in ("train", "val", "test")},
            "train_boxes": {c: boxes[c] for c in CLASSES}, "annotated": ANNOTATED, "dropped_from_train": dropped,
            "bags_in_two_splits": crossing,
            "clean_bags": {sp: sum(not r["objects"] for r in rows if r["split"] == sp) for sp in ("train", "val", "test")}}
    Path("results").mkdir(exist_ok=True)
    Path("results/data_v2.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

"""Version 3 of the data: seven datasets, sharper pictures, many more training bags.

What is new against datasets.py (version 2):
  - cut to the bag first, then shrink. Small items keep their detail
  - PIXray: 5,046 scans with 15,217 outlined items
  - every free training bag of HiXray, and every free clean bag of DvXray
  - the val and test bags of the six older scanners stay exactly the same. A checksum proves it

One command, no other files needed:   python -m xray_threat.prepare
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import shutil
import subprocess
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .bagcrop import bag_window, cut, to_window
from .datasets import HF, REMOTE, WEB, block_of, choose, fetch_file, fetch_zip, pair_id, resplit
from .taxonomy import ANNOTATED, CLASSES, LABELS, SOURCES

SIDE = 704
PIDRAY = "https://huggingface.co/datasets/Voxel51/PIDray/resolve/main/"
PIXRAY = "https://huggingface.co/datasets/likaiming/pixray/resolve/main/PIXray.rar"
# Checksums of the val and test names, and the PIDray split as packed bits. Both come from version 2.
CHECK = {"sixray": 138252532, "opixray": 313433772, "clcxray": 1330567342, "dvxray": 1241615855, "hixray": 3301451062}
PID = {
    "train": (
               "eNqtU0sSgyAMfU4XXfYIHMWj6dG4SXsEdrpgmlrAAEMMTKdvgQyG+D6RiFZgpgwPTGFjARDvgBvR+3hsx4HDQv5BInaulN/bmXSsuNO/4cx3fQ"
               "EC6aiOX5zMPUypZ+AbyUbH3eoWIo7aJaypNHMyOlGuEJq3Oq/jqMHhp6mQHSvYoArL96LL/YXT6EXR2pzBadienUAbw6cfBii7HKn1hjiJKalU"
               "3l7GzCb0xy39lOqtfUTsquhxIWEfVSvD2d4ZmkDNzUDLfgAQ4MqO"),
    "val": (
               "eNpjYGCo////AAMWwPgBiSP97/8fBI8fKMX8gQEPYPz//z8DeaD+7w8GagPuBww0B/xvIcHID/Q6JGyYn0OsZf+PHHg4fI0SB/b//xPrYnbz/X"
               "9o4Jv6/68P4FVgj8WFzP93UMNu+/v///8+QJtY2kOpAf///W2g0IhqPHH7///2Bip6l/kfUXH9/wDDgIHq73htBwB3czx3"),
    "test": (
               "eNrFkkEOhCAMRWtcjLsegTnJeDQ9mkfhCLN0YfxKiQwYpMzC+BaEQNL+31+iMy2wyuXDgH/qASuXBkDnLjzSFS9goQL9RE9hgG9GEBzhw3n0c7"
               "CRn+YmSXuz8Tg1EqEhkyqfhymNEH5xYr/Pnfkfu+f6yWs6BW+QrVayeyuB1ihQSbZ6AKa6YGMpUWcDPUQNltJL3O0OWBJupVmtas5sxcUGloT7"
               "MW8TvJPW")
}


def bits(text):
    b = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(text)), np.uint8))
    return np.where(b)[0].tolist()


# ---------------------------------------------------------------- one picture
def finish(img, out):
    """Find the bag, cut it out, shrink, save. Returns the window and a tiny grey copy (to find near copies)."""
    win = bag_window(img)
    small = cut(img, win)
    s = SIDE / max(small.shape[:2])
    if s < 1:
        small = cv2.resize(small, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(out, small, [cv2.IMWRITE_JPEG_QUALITY, 93])
    grey = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (24, 24), interpolation=cv2.INTER_AREA)
    return win, grey.astype(np.float32).ravel()


def _from_zip(job):
    path, files = job
    cv2.setNumThreads(1)
    z = zipfile.ZipFile(path)
    return [finish(cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR), o) for f, o in files]


def _from_disk(job):
    cv2.setNumThreads(1)
    return [finish(cv2.imread(f), o) for f, o in job[1]]


def many(fn, archive, files, parts=64):
    out = [None] * len(files)
    with ProcessPoolExecutor() as ex:
        for k, res in enumerate(ex.map(fn, [(archive, files[k::parts]) for k in range(parts)])):
            out[k::parts] = res
    return out


def place(rows, res):
    """Boxes and outlines relative to the bag window."""
    for r, (win, _) in zip(rows, res):
        for o in r["objects"]:
            o["box"] = to_window(o["box"], win)[0].clip(0, 1).round(5).tolist()
            if "poly" in o:
                o["poly"] = [[round(float(v), 5) for q in p for v in to_window([*q, *q], win)[0][:2]] for p in o["poly"]]
    return np.stack([t for _, t in res])


# ---------------------------------------------------------------- sources
def coco_source(s, out, tmp):
    coco = WEB.get(HF + f"annotations/{REMOTE[s]}_coco.json").json()
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)

    def row(i, split):
        w, h, name = i["width"], i["height"], Path(i["file_name"]).name
        objs = []
        for a in anns.get(i["id"], []):
            x, y, bw, bh = a["bbox"]
            b = [max(0, x / w), max(0, y / h), min(1, (x + bw) / w), min(1, (y + bh) / h)]
            if b[2] - b[0] >= 0.004 and b[3] - b[1] >= 0.004:
                objs.append({"label": LABELS[s][a["attributes"]["original_label"]], "box": b})
        return {"path": str(out / s / f"{i['id']:07d}.jpg"), "source": s, "split": split, "name": name, "file": i["file_name"],
                "group": {"sixray": name.split("_jpg")[0], "dvxray": pair_id(name)}.get(s, name), "objects": objs}

    base = choose(s, coco["images"], anns, random.Random(0))
    rows = [row(i, i["split"]) for i in base]
    if s in ("sixray", "clcxray", "dvxray"):
        rows = resplit(rows, s)
    return coco, base, row, rows


def extra(s, coco, base, row, rows):
    """Bags that version 2 did not use. Training only, and never from a block that holds a val or test bag."""
    have = {i["id"] for i in base}
    left = [i for i in coco["images"] if i["id"] not in have]
    if s == "dvxray":
        held = {block_of(s, r["group"]) for r in rows if r["split"] != "train"}
        new = [row(i, "train") for i in left]
        return [r for r in new if not r["objects"] and block_of(s, r["group"]) not in held]
    if s == "hixray":
        return [row(i, "train") for i in left if i["split"] == "train"]
    return []


def _from_bytes(files):
    cv2.setNumThreads(1)
    return [finish(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), o) for b, o in files]


def get_pidray(out, tmp):
    """The dataset has 9,482 single files. The same pictures also come as six big files, and that is much kinder to the server."""
    import pyarrow.parquet as pq

    S = WEB.get(PIDRAY + "samples.json").json()["samples"]
    S.sort(key=lambda s: Path(s["filepath"]).name)
    split = {i: k for k in PID for i in bits(PID[k])}
    place_of = {Path(S[i]["filepath"]).name: i for i in split}
    dst, res = {i: str(out / "pidray" / f"{i:05d}.jpg") for i in split}, {}
    with ProcessPoolExecutor() as ex:
        for k in range(6):
            f = fetch_file(PIDRAY.replace("main", "refs%2Fconvert%2Fparquet") + f"default/train/{k:04d}.parquet", tmp / f"pidray{k}.parquet")
            for part in pq.ParquetFile(f).iter_batches(400, columns=["image"]):
                got = [(place_of[Path(x["path"]).name], x["bytes"]) for x in part.column(0).to_pylist() if Path(x["path"]).name in place_of]
                jobs = [got[j::8] for j in range(8)]
                for job, r in zip(jobs, ex.map(_from_bytes, [[(b, dst[i]) for i, b in job] for job in jobs])):
                    res.update({i: v for (i, _), v in zip(job, r)})
            f.unlink()
    assert res.keys() == split.keys(), f"{len(split) - len(res)} PIDray pictures are missing"
    rows = []
    for i in sorted(split):
        objs = []
        for d, p in zip(S[i]["detections"]["detections"], S[i]["polylines"]["polylines"]):
            x, y, w, h = d["bounding_box"]
            objs.append({"label": LABELS["pidray"][d["label"]], "box": [x, y, x + w, y + h], "poly": [p["points"][0]]})
        rows.append({"path": dst[i], "source": "pidray", "split": split[i], "name": f"{i:05d}", "group": f"{i:05d}", "objects": objs})
    return rows, [res[i] for i in sorted(split)]


def get_pixray(out, tmp):
    box, rar = tmp / "pixray", tmp / "PIXray.rar"
    if not box.exists():
        fetch_file(PIXRAY, rar)
        if not shutil.which("bsdtar"):
            subprocess.run("apt-get update -qq && apt-get install -y -qq libarchive-tools", shell=True, check=True, stdout=subprocess.DEVNULL)
        box.mkdir()
        subprocess.run(["bsdtar", "-xf", str(rar), "-C", str(box)], check=True)
        rar.unlink()
    rows, files = [], []
    for f in sorted(box.glob("PIXray/*.json")):
        png = f.with_suffix(".png")
        with open(png, "rb") as fh:                              # true size from the PNG header
            head = fh.read(24)
        w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
        objs = []
        for o in json.loads(f.read_text())["objects"]:
            p = np.array(o["polygon"], float) / [w, h]
            p = p.clip(0, 1)
            if len(p) >= 3 and np.ptp(p[:, 0]) >= 0.004 and np.ptp(p[:, 1]) >= 0.004:
                objs.append({"label": LABELS["pixray"][o["label"]], "box": [*p.min(0), *p.max(0)], "poly": [p.tolist()]})
        dst = str(out / "pixray" / f"{f.stem}.jpg")
        rows.append({"path": dst, "source": "pixray", "split": "train", "name": f.stem, "group": f.stem, "objects": objs})
        files.append((str(png), dst))
    # Names are clock times (084707733 = 08:47:07). Ten minutes stay together.
    blocks = sorted({r["name"][:3] for r in rows})
    random.Random(0).shuffle(blocks)
    size, got, side = Counter(r["name"][:3] for r in rows), Counter(), {}
    for b in blocks:
        side[b] = next((k for k, share in (("test", 0.12), ("val", 0.08)) if got[k] < share * len(rows)), "train")
        got[side[b]] += size[b]
    for r in rows:
        r["split"] = side[r["name"][:3]]
    res = many(_from_disk, None, files)
    shutil.rmtree(box)
    return rows, res


# ---------------------------------------------------------------- all together
def drop_near(rows, T, limit=0.95):
    """Training bags that look almost the same as ANY val or test bag go out. Of augmented SIXray copies one stays."""
    F = T - T.mean(1, keepdims=True)
    F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-6
    train = np.array([r["split"] == "train" for r in rows])
    held, bad, seen, why = F[~train].T, set(), set(), Counter()
    idx = np.where(train)[0]
    for k in range(0, len(idx), 2000):
        near = (F[idx[k:k + 2000]] @ held).max(1) > limit
        for i in idx[k:k + 2000][near]:
            bad.add((rows[i]["source"], rows[i]["group"]))
    out = []
    for r in rows:
        key = (r["source"], r["group"])
        if r["split"] == "train":
            if key in bad:
                why[r["source"] + " near copy of a val or test bag"] += 1
                continue
            if r["source"] == "sixray":
                if key in seen:
                    why["sixray augmented copy"] += 1
                    continue
                seen.add(key)
        out.append(r)
    return out, dict(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/v3")
    ap.add_argument("--tmp", default="data/tmp")
    ap.add_argument("--small", type=int, default=0, help="quick test: only this many bags of each part")
    a = ap.parse_args()
    out, tmp = Path(a.out), Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    for s in SOURCES:
        (out / s).mkdir(parents=True, exist_ok=True)
    pick, rows, T = random.Random(0), [], []                       # `pick` follows version 2 step by step

    def add(new, res):
        T.append(place(new, res))
        rows.extend(new)

    for s in REMOTE:
        t = time.time()
        coco, base, row, part = coco_source(s, out, tmp)
        if not any(r["split"] == "val" for r in part):
            for r in pick.sample([r for r in part if r["split"] == "train"], 600):
                r["split"] = "val"
        sig = zlib.crc32("|".join(sorted(r["name"] for r in part if r["split"] != "train")).encode())
        assert sig == CHECK[s], f"{s}: the val or test bags changed"
        part += extra(s, coco, base, row, part)
        if a.small:
            part = random.Random(1).sample(part, min(a.small, len(part)))
        z = fetch_zip(REMOTE[s], tmp)
        add(part, many(_from_zip, str(z), [(r["file"], r["path"]) for r in part]))
        z.unlink()
        print(s, Counter(r["split"] for r in part), f"{time.time() - t:.0f} s", flush=True)
    for name, fn in (("pixray", lambda: get_pixray(out, tmp)), ("pidray", lambda: get_pidray(out, tmp))):
        t = time.time()
        new, res = fn()
        add(new, res)
        print(name, Counter(r["split"] for r in new), f"{time.time() - t:.0f} s", flush=True)
    rows, why = drop_near(rows, np.concatenate(T))
    sides = defaultdict(set)
    for r in rows:
        sides[(r["source"], r["group"])].add(r["split"])
        r.pop("file", None)
    assert all(len(v) == 1 for v in sides.values()), "a bag sits in two splits"
    (out / "index.json").write_text(json.dumps(rows))
    info = {"bags": {s: dict(Counter(r["split"] for r in rows if r["source"] == s)) for s in SOURCES},
            "total": dict(Counter(r["split"] for r in rows)),
            "clean_training_bags": sum(r["split"] == "train" and not r["objects"] for r in rows),
            "train_boxes": {c: n for c, n in ((c, sum(o["label"] == c for r in rows if r["split"] == "train" for o in r["objects"])) for c in CLASSES)},
            "dropped_from_training": why, "bags_in_two_splits": 0, "annotated": ANNOTATED}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "annotated"}, indent=1))
    print("DATA READY", flush=True)


if __name__ == "__main__":
    main()

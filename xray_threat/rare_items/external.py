"""Bags from other scanners, to test domain shift and false alarms on clean bags.

  sixray   test images with guns, knives, wrenches, pliers, scissors
  dvxray   clean bags (no prohibited item) from the DvXray test split

The source zips are large (0.9 GB and 7 GB) but not compressed, so we read only
the images we need with HTTP range requests.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import zipfile
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/FrenchCastle/xray-baggages-customs/resolve/main/"
SIXRAY_TO_OURS = {"Gun": "Gun", "Knife": "Knife", "Wrench": "Wrench", "Pliers": "Pliers", "Scissors": "Scissors"}


class RemoteFile(io.RawIOBase):
    """A read-only file over HTTP. Enough for zipfile."""

    def __init__(self, url):
        self.url, self.pos, self.s = url, 0, requests.Session()
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        for _ in range(5):
            r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
            if r.status_code == 206:
                break
        r.raise_for_status()
        buf[:len(r.content)] = r.content
        self.pos += len(r.content)
        return len(r.content)


def fetch(name: str, wanted: list[str], out: Path):
    z = zipfile.ZipFile(io.BufferedReader(RemoteFile(BASE + f"images_{name}.zip"), 1 << 19))
    for f in wanted:
        dst = out / Path(f).name
        if not dst.exists():
            dst.write_bytes(z.read(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/external")
    ap.add_argument("--n-sixray", type=int, default=400)
    ap.add_argument("--n-clean", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out)
    rng = random.Random(0)
    for name, n in (("sixray_yolo_subset", a.n_sixray), ("dvxray", a.n_clean)):
        coco = requests.get(BASE + f"annotations/{name}_coco.json", timeout=120).json()
        anns = {}
        for x in coco["annotations"]:
            anns.setdefault(x["image_id"], []).append(x)
        want_items = name != "dvxray"
        pool = [im for im in coco["images"] if im["split"] == "test" and bool(anns.get(im["id"])) == want_items]
        pool.sort(key=lambda im: im["file_name"])
        pick = rng.sample(pool, min(n, len(pool)))
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        fetch(name, [im["file_name"] for im in pick], folder)
        gts = {}
        for im in pick:
            objs = anns.get(im["id"], [])
            gts[Path(im["file_name"]).name] = {
                "boxes": [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in (o["bbox"] for o in objs)],
                "labels": [SIXRAY_TO_OURS[o["attributes"]["original_label"]] for o in objs] if want_items else []}
        (out / f"{name}.json").write_text(json.dumps(gts))
        print(name, len(gts), "images")


if __name__ == "__main__":
    main()

"""Put the diffusion patches (made on a GPU) back into their bags and write labels.

Each patch is a small window that Stable Diffusion redrew. The rest of the bag is
the untouched original, pixel for pixel.
"""
import json
import sys
from pathlib import Path

import cv2

from xray_threat.data import yolo_line

src, work = Path(sys.argv[1]), Path("data/work")
records = json.loads((work / "records.json").read_text())
train = set(json.loads((work / "splits.json").read_text())["train"])
out = work / "syn_diffusion"
for d in ("images", "labels"):
    (out / d).mkdir(parents=True, exist_ok=True)
meta = json.loads((src / "meta.json").read_text())
for m in meta:
    assert m["bag"] in train, "a bag outside the training split was used"
    r = records[m["bag"]]
    img, patch = cv2.imread(r["path"]), cv2.imread(str(src / m["file"]))
    h, w = patch.shape[:2]
    img[m["y"]:m["y"] + h, m["x"]:m["x"] + w] = patch
    name = f"syn_diffusion_{Path(m['file']).stem}"
    cv2.imwrite(str(out / "images" / f"{name}.png"), img)
    lines = [yolo_line(o["label"], o["box"], r["w"], r["h"]) for o in r["objects"]] + [yolo_line(m["label"], m["box"], r["w"], r["h"])]
    (out / "labels" / f"{name}.txt").write_text("\n".join(lines))
print(len(meta), "pictures", {c: sum(m["label"] == c for m in meta) for c in ("Gun", "Bullet")})

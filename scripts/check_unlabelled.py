"""Items that a dataset never labelled: how many does each model find? And a sheet of random finds to check by eye."""
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from xray_threat.loader import V2, load_index, read  # noqa: E402
from xray_threat.taxonomy import ANNOTATED, THREATS  # noqa: E402

rows, rep = load_index(V2, "test"), {}
for name, run in (("with_mask", "partial_on"), ("without_mask", "partial_off")):
    P = json.loads(Path(f"runs/multi/{run}/pred_test.json").read_text())
    c = collections.Counter("labelled_classes" if l in ANNOTATED[r["source"]] else "threats_never_labelled" if l in THREATS else "everyday_items_never_labelled"
                            for r, p in zip(rows, P) for l, s in zip(p["labels"], p["scores"]) if s >= 0.25)
    rep[name] = dict(c)                                        # threats that nobody labelled are mostly ghosts: see scripts/ghosts.py
rows, P = load_index(split="test"), json.loads((Path(sys.argv[1]) / "pred_test.json").read_text())
finds = [(i, k) for i, (r, p) in enumerate(zip(rows, P)) for k, (l, s) in enumerate(zip(p["labels"], p["scores"]))
         if s >= 0.5 and l in ("Phone", "Laptop") and l not in ANNOTATED[r["source"]]]
tiles = []
for j in np.random.default_rng(0).permutation(len(finds))[:30]:
    i, k = finds[j]
    img, (x1, y1, x2, y2) = read(rows[i]), P[i]["boxes"][k]
    h, w = img.shape[:2]
    cx, cy, s = (x1 + x2) / 2 * w, (y1 + y2) / 2 * h, max((x2 - x1) * w, (y2 - y1) * h) * 0.8
    pad = cv2.copyMakeBorder(img, 300, 300, 300, 300, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    t = cv2.resize(pad[int(cy - s + 300):int(cy + s + 300), int(cx - s + 300):int(cx + s + 300)], (220, 220), interpolation=cv2.INTER_AREA)
    f = 220 / (2 * s)
    cv2.rectangle(t, tuple(int(v) for v in (110 - (x2 - x1) * w * f / 2, 110 - (y2 - y1) * h * f / 2)), tuple(int(v) for v in (110 + (x2 - x1) * w * f / 2, 110 + (y2 - y1) * h * f / 2)), (200, 60, 0), 2)
    cv2.putText(t, f"{len(tiles) + 1} {P[i]['labels'][k]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1, cv2.LINE_AA)
    tiles.append(t)
cv2.imwrite("runs/unlabelled_to_check.png", np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, 30, 6)]))     # count the right ones by hand
cv2.imwrite("images/unlabelled.jpg", np.vstack([np.hstack(tiles[k:k + 6]) for k in (0, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
rep["phones_and_laptops_found_by_main_model"] = len(finds)
old = json.loads(Path("results/unlabelled.json").read_text()) if Path("results/unlabelled.json").exists() else {}
Path("results/unlabelled.json").write_text(json.dumps({**old, **rep}, indent=1))
print(json.dumps(rep, indent=1))

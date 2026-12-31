"""Example bags, the six-scanner sheet, the misses and the heat maps. Test bags only, original pictures (scripts/save_full_bags.py)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from make_figures import NAME, sheet, tile  # noqa: E402
from xray_threat.bagcrop import bag_window, from_window  # noqa: E402
from xray_threat.inspector import Inspector, draw  # noqa: E402
from xray_threat.loader import load_index, read  # noqa: E402
from xray_threat.metrics import iou_matrix  # noqa: E402

model, small, rng = Inspector(threads=2), Inspector(config="inspector_small.json", threads=2), np.random.default_rng(3)
FILE = {x["row"]: x["file"] for x in json.loads(Path("data/full/index.json").read_text())}
rows = [r for r in load_index(split="test") if r["path"] in FILE]


def full(r):
    img = cv2.imread(FILE[r["path"]])
    (h, w), win = img.shape[:2], bag_window(img)
    truth = [(o["label"], from_window([o["box"]], win)[0] * [w, h, w, h]) for o in r["objects"]]
    return img, truth


def check(r):
    """right = every labelled threat is found; missed = no labelled threat is found."""
    img, truth = full(r)
    out = model(img)
    real = [t for t in truth if t[0] in model.threats]
    hit = [any(d["label"] == c and iou_matrix([d["box"]], [b])[0, 0] > 0.5 for d in out["detections"]) for c, b in real]
    return img, truth, out, hit


def pick(source, want, tries=80, clean=False):
    idx = [i for i, r in enumerate(rows) if r["source"] == source and (not r["objects"] if clean else r["objects"])]
    for i in rng.permutation(idx)[:tries]:
        img, truth, out, hit = check(rows[i])
        if min(img.shape[:2]) < 150:
            continue
        if want(truth, out, hit, *([img] if clean else [])):
            return img, truth, out
    return None


def main():
    good = lambda t, o, h: len(h) > 0 and all(h) and o["decision"] == "alarm"
    declare = lambda t, o, h: len(o["detections"]) >= 2 and not h
    six = {s: pick(s, declare if s == "hixray" else good) for s in NAME}
    names = lambda t: ", ".join(sorted({c for c, _ in t})) or "clean bag"
    sheet([tile(draw(i, o), 640, 460) for i, _, o in six.values()], [f"{NAME[s]}" for s in six], 3, "images/six_scanners.jpg", 4.2, 3.2)

    boxes = lambda o: [d["box"] for d in o["detections"]]
    touched = lambda t, o: any(c in model.threats and iou_matrix(boxes(o), [b]).max() > 0.1 for c, b in t) if o["detections"] else False
    bad = [(s, pick(s, lambda t, o, h: len(h) > 0 and not any(h) and not touched(t, o), 400)) for s in ("dvxray", "opixray", "sixray")]     # no box near the item at all
    bad = [(s, b) for s, b in bad if b]
    tiles = []
    for s, (img, truth, out) in bad:
        im = draw(img, out)
        for c, b in truth:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 0), 2)
        tiles.append(tile(im, 640, 460))
    sheet(tiles, [f"{NAME[s]}: missed {names([t for t in b[1] if t[0] in model.threats])} (black box)" for s, b in bad], 3, "images/misses.jpg", 4.2, 3.2)

    ex = Path("ui/web/examples")
    ex.mkdir(parents=True, exist_ok=True)
    for f in ex.glob("*"):
        f.unlink()
    info, clean = [], pick("dvxray", lambda t, o, h, i: o["decision"] == "clear" and small(i)["decision"] == "clear", clean=True)      # the browser page uses the small model
    chosen = [(s, *six[s][:2]) for s in NAME] + [("dvxray", *clean[:2]), (bad[0][0], *bad[0][1][:2])]
    for k, (s, img, truth) in enumerate(chosen):
        f = f"{k + 1}_{s}.jpg"
        cv2.imwrite(str(ex / f), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        info.append({"file": f, "scanner": NAME[s], "truth": f"Really inside: {names(truth).lower()}"})
    Path("ui/web/examples/examples.json").write_text(json.dumps(info, indent=1))


def heat(run):
    from xray_threat.explain import Looker
    from xray_threat.infer import size_of

    look, tiles, titles = Looker(Path(run) / "last.pt", size_of(run)), [], []
    for s in ("pidray", "sixray", "clcxray", "dvxray"):
        for i in rng.permutation([i for i, r in enumerate(rows) if r["source"] == s and len(r["objects"]) >= 1])[:60]:
            r, img = rows[i], read(rows[i])
            x, (k, left, top) = look.tensor(img)
            label = next((o["label"] for o in r["objects"] if o["label"] in model.threats), None)
            if label is None:
                continue
            cam, score = look.gradcam(x, label)
            if score < 0.5 or min(img.shape[:2]) < 150:
                continue
            h, w = img.shape[:2]
            m = cv2.resize(cam[top:top + round(h * k), left:left + round(w * k)], (w, h)).clip(0, 1)
            color = cv2.applyColorMap((255 * m).astype(np.uint8), cv2.COLORMAP_INFERNO)
            a = (0.75 * m ** 0.6)[..., None]
            both = np.hstack([img, np.full((h, 8, 3), 255, np.uint8), (img * (1 - a) + color * a).astype(np.uint8)])
            tiles.append(tile(both, 900, 360))
            titles.append(f"{NAME[s]}: why {label.lower()}?")
            break
    sheet(tiles, titles, 2, "images/gradcam.jpg", 6, 2.7)


if __name__ == "__main__":
    main()
    heat(sys.argv[1])

"""Run a trained detector on a split and save raw predictions as JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import CLASSES


def ground_truth(records, ids) -> dict:
    return {str(i): {"boxes": [o["box"] for o in records[i]["objects"]],
                     "labels": [o["label"] for o in records[i]["objects"]]} for i in ids}


def yolo_predict(weights: str, paths: list[str], imgsz: int, conf=0.001) -> list[dict]:
    from ultralytics import YOLO

    model = YOLO(weights, task="detect")
    out = []
    for k in range(0, len(paths), 32):
        for r in model.predict(paths[k:k + 32], imgsz=imgsz, conf=conf, iou=0.6, max_det=100, batch=32,
                               verbose=False, device="cpu"):
            b = r.boxes
            out.append({"boxes": b.xyxy.round(decimals=2).tolist(),
                        "scores": [round(s, 5) for s in b.conf.tolist()],
                        "labels": [CLASSES[int(c)] for c in b.cls.tolist()]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="test", help="val, test, unseen, or clean (DvXray bags with no threat)")
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--imgsz", type=int, default=352)
    ap.add_argument("--external", default="data/external")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work = Path(a.work)
    records = json.loads((work / "records.json").read_text())
    if a.split == "clean":
        ids = list(json.loads((Path(a.external) / "dvxray.json").read_text()))
        paths = [str(Path(a.external) / "dvxray" / k) for k in ids]
    else:
        ids = json.loads((work / "splits.json").read_text())[a.split]
        paths = [records[i]["path"] for i in ids]
    preds = yolo_predict(a.weights, paths, a.imgsz)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(zip(map(str, ids), preds))))


if __name__ == "__main__":
    main()

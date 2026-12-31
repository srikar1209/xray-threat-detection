"""Export the chosen YOLO to ONNX and measure speed on this machine's CPU."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import time
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=352)
    ap.add_argument("--work", default="data/work")
    ap.add_argument("--out", default="results/rare_items/latency.json")
    a = ap.parse_args()
    from ultralytics import YOLO

    Path("models").mkdir(exist_ok=True)
    path = YOLO(a.weights).export(format="onnx", imgsz=a.imgsz, simplify=True, opset=17, nms=False, end2end=False)
    shutil.move(path, "models/detector.onnx")

    from .detector import Detector

    records = json.loads((Path(a.work) / "records.json").read_text())
    ids = json.loads((Path(a.work) / "splits.json").read_text())["test"][:200]
    imgs = [cv2.imread(records[i]["path"]) for i in ids]
    rep = {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(), "imgsz": a.imgsz,
           "onnx_mb": round(Path("models/detector.onnx").stat().st_size / 1e6, 1),
           "what": "one bag at a time: resize, model, NMS, calibration, triage"}
    for line in Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []:
        if line.startswith("model name"):
            rep["cpu"] = line.split(":")[1].strip()
            break
    det = Detector()
    for im in imgs[:20]:
        det(im)
    for name, run in (("one_look_ms", det.look), ("full_service_ms", det)):     # the service looks 3 times
        ms = []
        for im in imgs:
            t = time.perf_counter()
            run(im)
            ms.append((time.perf_counter() - t) * 1000)
        rep[name] = {"median": round(float(np.median(ms)), 1), "p95": round(float(np.quantile(ms, .95)), 1)}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

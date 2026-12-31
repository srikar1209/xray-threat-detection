"""How long does one bag take in the live system? Full pictures, all steps, no network."""
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from xray_threat.inspector import Inspector  # noqa: E402

imgs = [cv2.imread(str(p)) for p in sorted(Path("ui/web/examples").glob("*.jpg"))]
out = {"cores": os.cpu_count(), "machine": platform.machine()}
cfg = json.loads(Path("models/inspector.json").read_text())
for name, kw in (("full_ms", {}), ("full_int8_ms", {"detector": cfg["detector"].replace(".onnx", "_int8.onnx")}), ("one_look_no_outline_ms", {"looks": 1})):
    if not Path("models", kw.get("detector", cfg["detector"])).exists():       # the INT8 file of the big model is made by compress.py and not in the repo
        continue
    m, t = Inspector(**kw), []
    for k in range(80):
        a = time.perf_counter()
        m(imgs[k % len(imgs)], outlines=name != "one_look_no_outline_ms")
        t.append((time.perf_counter() - a) * 1000)
    t = t[8:]
    out[name] = {"median": round(float(np.median(t)), 1), "p95": round(float(np.quantile(t, 0.95)), 1)}
Path("results/speed.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

"""Run the real live system (ONNX, own bag cut, three looks) on the original pictures and compare with the PyTorch study.

Needs the original pictures: python scripts/full_bags.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from xray_threat.bagcrop import bag_window, cut  # noqa: E402
from xray_threat.evaluate_multi import score  # noqa: E402
from xray_threat.inspector import Inspector  # noqa: E402
from xray_threat.loader import load_index  # noqa: E402

run, config = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "inspector.json"
out = sys.argv[3] if len(sys.argv) > 3 else "results/live_check.json"
rows, full = load_index(split="test"), {x["row"]: x["file"] for x in json.loads(Path("data/full/index.json").read_text())}
study = json.loads((run / "pred_test_flips.json").read_text())
idx = [i for i, r in enumerate(rows) if r["path"] in full]
m, live, same, agree = Inspector(config=config), [], [], []
best = lambda q: max([v for v, l in zip(m.calibrate(q["scores"], q["labels"]), q["labels"]) if l in m.threats], default=0) if q["scores"] else 0
for i in idx:
    img = cv2.imread(full[rows[i]["path"]])
    p = m.raw(cut(img, bag_window(img)))
    live.append(p)
    a, b = best(p), best(study[i])
    same.append(abs(a - b))
    agree.append((a >= m.low) == (b >= m.low) and (a >= m.high) == (b >= m.high))
part = [rows[i] for i in idx]
rep = {"bags": len(idx), "mAP50_live": score(part, live, full=False)["mean_over_scanners_mAP50"],
       "mAP50_study": score(part, [study[i] for i in idx], full=False)["mean_over_scanners_mAP50"],
       "same_decision": round(float(np.mean(agree)), 4), "median_score_difference": round(float(np.median(same)), 5)}
Path(out).write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))

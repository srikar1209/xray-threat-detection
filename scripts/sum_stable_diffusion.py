"""Sum up the Stable Diffusion test: runs/sd/arm_<way>_<seed>.json and the job's log -> results/rare_items/stable_diffusion.json."""
import json
import re
from pathlib import Path

import numpy as np

runs = [json.loads(f.read_text()) for f in sorted(Path("runs/sd").glob("arm_*.json"))]
ways = [w for w in ("oversample", "physics", "diffusion", "both") if any(r["arm"] == w for r in runs)]
stat = lambda v: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0}
seeds = sorted({r["seed"] for r in runs})
assert all(sorted(r["seed"] for r in runs if r["arm"] == w) == seeds for w in ways), "some runs are missing"
arms = {w: {k: stat([r[k] for r in runs if r["arm"] == w]) for k in ("rare_recall", "rare_AP50", "mAP50")} for w in ways}
for w in ways:
    arms[w]["recall"] = {c: stat([r["recall"][c] for r in runs if r["arm"] == w])["mean"] for c in ("Gun", "Bullet")}
# The job itself compares the ways bag by bag (mean over seeds, 2,000 resamples) and prints: DIFF a - b change [low, high]
log = Path("runs/sd/final.log").read_text()
tests = {f"{a}_minus_{b}": {"rare_recall_change": float(d), "ci95": [float(lo), float(hi)]}
         for a, b, d, lo, hi in re.findall(r"^DIFF (\w+) - (\w+) (\S+) \[(\S+), (\S+)\]$", log, re.M)}
pictures = int(re.search(r"MAKE DONE (\d+)", log).group(1))
rep = {"seeds": len(seeds), "new_pictures": pictures, "steps_per_run": sorted({r["steps"] for r in runs}), "arms": arms, "tests": tests}
Path("results/rare_items/stable_diffusion.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))

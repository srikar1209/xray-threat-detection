"""How many DvXray bags have one view in the public train split and the other in the public test split?"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

rows, side = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "data/multi/dvxray.json").read_text()), defaultdict(set)
for r in rows:
    side[re.sub(r"_(OL|SD)\.", ".", r["file"])].add(r["split"])
bad = sum("train" in v and len(v) > 1 for v in side.values())
Path("results/leaks.json").write_text(json.dumps({"dvxray_bags": len(side), "dvxray_bags_in_two_public_splits": bad}, indent=1))
print(len(side), bad)

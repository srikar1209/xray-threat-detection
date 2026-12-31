"""Pack the parts of this project that a GPU machine needs into one small folder (no comments, no unused functions)."""
import ast
import json
import sys
import zlib
from pathlib import Path

KEEP = {"taxonomy": None, "bagcrop": None, "loader": None, "train": None, "infer": None, "fusion": None, "evaluate_multi": None, "prepare": None,
        "multi_data": {"HF", "REMOTE", "Polite", "WEB", "fetch_file", "fetch_zip", "pair_id", "choose", "block_of", "resplit"},
        "synth": {"WHITE", "cut_out", "remove_background", "transform", "thickness", "bag_mask"},
        "metrics": {"iou_matrix", "match", "average_precision"}, "inspector": {"fuse_fractions"}}
IMPORTS = {"synth": "import cv2\nimport numpy as np\n", "inspector": "import numpy as np\nfrom .fusion import fuse\n",
           "multi_data": "import random\nimport re\nimport threading\nimport time\nfrom collections import Counter, defaultdict\nfrom concurrent.futures import ThreadPoolExecutor\nfrom pathlib import Path\n",
           "metrics": "import numpy as np\n"}


def slim(name):
    tree = ast.parse(Path(f"xray_threat/{name}.py").read_text())
    want = KEEP[name]
    body = []
    for n in tree.body:
        if want is not None:
            names = {n.name} if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else {t.id for t in getattr(n, "targets", []) if isinstance(t, ast.Name)}
            if not names & want:
                continue
        body.append(n)
    tree.body = body
    for n in ast.walk(tree):                                      # drop docstrings
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    text = ast.unparse(tree)
    return ("from __future__ import annotations\n" + IMPORTS[name] if want is not None else "") + text + "\n"


out = Path(sys.argv[1])
(out / "xray_threat").mkdir(parents=True, exist_ok=True)
files = {f"xray_threat/{n}.py": slim(n) for n in KEEP}
files["run.py"] = Path("gpu/run.py").read_text()
for f, text in files.items():
    assert "`" not in text and "${" not in text, f
    (out / f).write_text(text)
(out / "xray_threat/__init__.py").write_text("")
print(json.dumps({f: [len(t), zlib.crc32(t.encode())] for f, t in files.items()}), sum(map(len, files.values())))

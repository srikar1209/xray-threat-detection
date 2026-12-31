"""Make the three Kaggle notebooks. They hold all code that they need, so you only import them and press "Save & Run All".

  notebooks/kaggle_train.ipynb       the two big detectors, side by side (about 9 hours)
  notebooks/kaggle_small.ipynb       the small detector for the browser (about 4 hours)
  notebooks/kaggle_stable_diffusion.ipynb   does Stable Diffusion help? 20 detectors decide (about 3 hours)
"""
import ast
import json
from pathlib import Path

# the parts of xray_threat that the GPU machine needs. None = the whole file
KEEP = {"taxonomy": None, "bagcrop": None, "loader": None, "train": None, "infer": None, "fusion": None, "evaluate": None, "prepare": None,
        "datasets": {"HF", "REMOTE", "Polite", "WEB", "fetch_file", "fetch_zip", "pair_id", "choose", "block_of", "resplit"},
        "synth": {"WHITE", "cut_out", "remove_background", "transform", "thickness", "bag_mask"},
        "metrics": {"iou_matrix", "match", "average_precision"}, "inspector": {"fuse_fractions"}}
IMPORTS = {"synth": "import cv2\nimport numpy as np\n", "inspector": "import numpy as np\nfrom .fusion import fuse\n",
           "datasets": "import random\nimport re\nimport threading\nimport time\nfrom collections import Counter, defaultdict\nfrom concurrent.futures import ThreadPoolExecutor\nfrom pathlib import Path\n",
           "metrics": "import numpy as np\n"}


def slim(name):
    """One module without docstrings, comments and unused functions."""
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


code = lambda s: {"cell_type": "code", "metadata": {"trusted": True}, "execution_count": None, "outputs": [], "source": s}
text = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
ORDER = ["taxonomy", "bagcrop", "fusion", "inspector", "metrics", "synth", "datasets", "infer", "evaluate", "loader", "train", "prepare"]
files = [code(f"%%writefile xray_threat/{n}.py\n" + slim(n)) for n in ORDER] + [code("%%writefile run.py\n" + Path("scripts/gpu/run.py").read_text())]
META = {"kernelspec": {"language": "python", "display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True, "language": "python", "sourceType": "notebook"}}
save = lambda name, cells: Path("notebooks", name).write_text(json.dumps({"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 4}, indent=1))
START = "!mkdir -p xray_threat /tmp/c && touch xray_threat/__init__.py\n!pip -q install ultralytics==8.4.265{} 2>&1 | tail -2\n!python -c \"import torch, ultralytics; print(torch.__version__, ultralytics.__version__, torch.cuda.device_count())\""

save("kaggle_train.ipynb", [
    text("# X-ray threat detection: GPU training\nSeven public X-ray datasets (academic use only), two detectors at 640 px, tested on bags that were never used for training.\n\n"
         "**How to run:** Settings > Accelerator > GPU T4 x2, internet on. Then Save Version > Save & Run All. After about 9 hours, download `xray_models.zip` from the Output tab and unpack it into `runs/v3/`.\n\n"
         "The job first runs a rehearsal of all steps on a few bags. If something is broken, it stops after minutes, not after hours."),
    code(START.format("")), *files, code("!python run.py")])
small = json.dumps([dict(name="n512", model="yolo11n", size=512, batch=64, lr=0.0015, workers=3)])
save("kaggle_small.ipynb", [
    text("# X-ray threat detection: the small detector for the browser\nSame steps as `kaggle_train.ipynb`, with a small model at 512 px. About 4 hours. Unpack `xray_models.zip` into `runs/v3/`."),
    code(START.format("")), *files, code(f"import os\nos.environ['XJOBS'] = {small!r}\nos.environ['XMIN'] = '200'\n!python run.py")])
save("kaggle_stable_diffusion.ipynb", [
    text("# X-ray threat detection: does Stable Diffusion help?\nLoRA and ControlNet learn to draw guns and bullets in bags. Then 20 small detectors (4 ways x 5 seeds) show if the new pictures help. "
         "About 3 hours. Unpack `xray_diffusion.zip` into `runs/sd/`."),
    code(START.format(" diffusers==0.42.0 peft==0.21.2 transformers==5.20.2 accelerate").replace("\n!pip -q install", "\n!pip -q uninstall -y torchao 2>&1 | tail -1\n!pip -q install", 1)),
    *(f for f in files if any(f"/{n}.py\n" in f["source"][:60] for n in ("taxonomy", "bagcrop", "datasets", "prepare"))),
    *(code(f"%%writefile /tmp/c/{n}.py\n" + Path(f"scripts/gpu/sd_study/{n}.py").read_text()) for n in ("det", "dif", "fin")),
    code("%%writefile run_sd.py\n" + Path("scripts/gpu/run_sd.py").read_text()), code("!python run_sd.py")])
print("notebooks ready")

"""Make the three Kaggle notebooks. They hold all code that they need, so you only import them and press "Save & Run All".

  notebooks/kaggle_train.ipynb       the two big detectors, side by side (about 9 hours)
  notebooks/kaggle_small.ipynb       the small detector for the browser (about 4 hours)
  notebooks/kaggle_stable_diffusion.ipynb   does Stable Diffusion help? 20 detectors decide (about 3 hours)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

box = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, "scripts/bundle_gpu.py", str(box)], check=True, stdout=subprocess.DEVNULL)
code = lambda s: {"cell_type": "code", "metadata": {"trusted": True}, "execution_count": None, "outputs": [], "source": s}
text = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
ORDER = ["taxonomy", "bagcrop", "fusion", "inspector", "metrics", "synth", "multi_data", "infer", "evaluate_multi", "loader", "train", "prepare"]
files = [code(f"%%writefile xray_threat/{n}.py\n" + (box / f"xray_threat/{n}.py").read_text()) for n in ORDER] + [code("%%writefile run.py\n" + Path("gpu/run.py").read_text())]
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
    *(f for f in files if any(f"/{n}.py\n" in f["source"][:60] for n in ("taxonomy", "bagcrop", "multi_data", "prepare"))),
    *(code(f"%%writefile /tmp/c/{n}.py\n" + Path(f"gpu/sd_study/{n}.py").read_text()) for n in ("det", "dif", "fin")),
    code("%%writefile run_sd.py\n" + Path("gpu/run_sd.py").read_text()), code("!python run_sd.py")])
print("notebooks ready")

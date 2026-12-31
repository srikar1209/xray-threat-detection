"""Check that the diffusion code runs start to end, with a tiny random model on CPU.

This proves the code works. It says nothing about image quality.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from diffusers import AutoencoderKL, StableDiffusionPipeline

tmp = Path(tempfile.mkdtemp())
vae = AutoencoderKL(block_out_channels=(8, 8, 8, 8), norm_num_groups=8, latent_channels=4, layers_per_block=1,
                    down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4)
pipe = StableDiffusionPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-torch", vae=vae,
                                               safety_checker=None)
pipe.save_pretrained(tmp / "tiny")
work = tmp / "work"
work.mkdir()
for f in ("records.json", "splits.json"):
    (work / f).write_text(Path("data/work", f).read_text())
common = ["--base", str(tmp / "tiny"), "--models", str(tmp / "models"), "--work", str(work), "--size", "128"]
run = lambda *a: subprocess.run([sys.executable, "-m", "xray_threat.diffusion", *a, *common], check=True)
run("lora", "--steps", "3")
run("controlnet", "--steps", "3")
run("generate", "--per-class", "2", "--infer-steps", "2")
images = list((work / "syn_diffusion/images").glob("*.png"))
labels = list((work / "syn_diffusion/labels").glob("*.txt"))
assert len(images) == len(labels) > 0, "nothing was generated"
print("OK:", len(images), "images with labels")

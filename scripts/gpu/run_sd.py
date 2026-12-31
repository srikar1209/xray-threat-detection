"""Does Stable Diffusion help to find rare threats? GPU job: rehearsal, LoRA, ControlNet, 300 new pictures, then 20 small detectors (4 ways x 5 seeds)."""

import os, shutil, subprocess, sys, threading, time, zipfile
from pathlib import Path

HERE, C, OUT, PY, T0 = Path("/kaggle/working"), Path("/tmp/c"), Path("/kaggle/working/dif"), sys.executable, time.time()
OUT.mkdir(parents=True, exist_ok=True)
say = lambda *a: print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)
tail = lambda log, n=1: "\n".join((OUT / log).read_text(errors="replace").strip().splitlines()[-n:])[-1800:]
WAYS = "oversample,physics,diffusion,both"


def sh(cmd, log="dif.log", gpu=0):
    say("start", cmd)
    p = subprocess.run(
        f"{cmd} >> {OUT}/{log} 2>&1", shell=True, cwd=C, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    )
    say("exit", p.returncode, tail(log, 2 if p.returncode == 0 else 25))
    if p.returncode:
        sys.exit(f"STOPPED at: {cmd}")


def raw_pictures():
    """All PIDray pictures from the six big files, so the old code finds them on disk and sends no request."""
    sys.path.insert(0, str(HERE))
    import pyarrow.parquet as pq
    from xray_threat.datasets import WEB, fetch_file
    from xray_threat.prepare import PIDRAY

    names = sorted(Path(s["filepath"]).name for s in WEB.get(PIDRAY + "samples.json").json()["samples"])
    at, box = {n: i for i, n in enumerate(names)}, C / "data/pid"
    box.mkdir(parents=True, exist_ok=True)
    for k in range(6):
        f = fetch_file(
            PIDRAY.replace("main", "refs%2Fconvert%2Fparquet") + f"default/train/{k:04d}.parquet", C / f"{k}.parquet"
        )
        for part in pq.ParquetFile(f).iter_batches(400, columns=["image"]):
            for x in part.column(0).to_pylist():
                if Path(x["path"]).name in at:  # the files also hold one preview picture
                    (box / f"raw{at[Path(x['path']).name]:05d}.png").write_bytes(x["bytes"])
        f.unlink()
    got = len(list(box.glob("raw*.png")))
    say("raw pictures", got)
    assert got == len(names) == 9482, (got, len(names))


def keep():
    for f in sorted((C / "arms/runs").glob("*/score.json")):
        shutil.copy(f, OUT / f"arm_{f.parent.name}.json")


raw_pictures()
sh(f"{PY} -c 'import det; det.pidray()'")
for a, b, n in ((20, 20, 2), (1200, 3000, 150)):  # first a short rehearsal of every step
    shutil.rmtree(C / "out/dif", ignore_errors=True)
    shutil.rmtree(C / "arms", ignore_errors=True)
    sh(f"{PY} dif.py lora {a}")
    sh(f"{PY} dif.py controlnet {b}")
    sh(f"{PY} dif.py make {n}")
    say("pictures", len(list((C / "out/dif/syn").glob("*.png"))))
    shutil.copytree(C / "out/dif/syn", OUT / "pictures", dirs_exist_ok=True)
    sh(
        f"{PY} fin.py arms {'diffusion' if n == 2 else 'oversample'} 0"
    )  # makes the data for all ways, then trains the first detector
    say("REHEARSAL FINE" if n == 2 else "all pictures are ready")
shutil.copytree(C / "out/dif/lora", OUT / "lora", dirs_exist_ok=True)


def half(gpu, jobs):
    for names, seeds in jobs:
        sh(f"{PY} fin.py arms {names} {seeds}", f"arms{gpu}.log", gpu)
        keep()


run = [
    threading.Thread(target=half, args=q)
    for q in ((0, [(WAYS, "0,1"), ("oversample,physics", "4")]), (1, [(WAYS, "2,3"), ("diffusion,both", "4")]))
]
[t.start() for t in run]
[t.join() for t in run]
sh(f"{PY} fin.py arms {WAYS} 0,1,2,3,4", "final.log")  # all runs exist, so this only compares them
keep()
say(
    "RESULT",
    len(list(OUT.glob("arm_*.json"))),
    "runs\n" + "\n".join(l for l in tail("final.log", 40).splitlines() if l.startswith(("ARM", "DIFF"))),
)
with zipfile.ZipFile(HERE / "xray_diffusion.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(OUT))
say("ZIP", round((HERE / "xray_diffusion.zip").stat().st_size / 1e6, 1), "MB")
say("ALL DONE")

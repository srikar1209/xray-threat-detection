"""Everything on the GPU machine: data, a short rehearsal of all steps, two trainings side by side, scores, one zip.

The rehearsal runs the whole chain on a few bags. If any part of it fails, the job stops at once and wastes no GPU hours.
"""
import json, os, random, shutil, signal, subprocess, sys, threading, time, zipfile
from pathlib import Path

TEST = "--test" in sys.argv
OUT = Path(os.environ.get("XOUT", "/kaggle/working/out")).absolute()
OUT.mkdir(parents=True, exist_ok=True)
DATA, PY = os.environ.get("XDATA", "/tmp/v3"), sys.executable
MIN = float(os.environ.get("XMIN", 4 if TEST else 480))
JOBS = [dict(name="m640", model="yolo11m", batch=16, lr=8e-4, workers=2), dict(name="s640", model="yolo11s", batch=32, lr=1e-3, workers=3)]
JOBS = json.loads(os.environ["XJOBS"]) if "XJOBS" in os.environ else JOBS
T0 = time.time()
say = lambda *a: print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def tail(log, n=1):
    try:
        return "\n".join((OUT / log).read_text(errors="replace").strip().splitlines()[-n:])[-1800:]
    except OSError:
        return "no log yet"


def step(cmd, log, gpu=None):
    say("start", cmd[:150])
    env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": str(gpu)} if gpu is not None else {})}
    code = subprocess.run(f"{cmd} > {OUT}/{log} 2>&1", shell=True, env=env).returncode
    say("exit", code, tail(log, 3 if code == 0 else 25))
    return code


def stop(why):
    say("STOPPED:", why)
    sys.exit(1)


def get_data(stall=float(os.environ.get("XSTALL", 600))):
    """Build the data. Shows progress. If nothing new arrives for 10 minutes, it writes down where the step hangs and starts it again."""
    cmd = [PY, "-X", "faulthandler", "-m", "xray_threat.prepare", "--out", DATA, "--tmp", "/tmp/zips", *(["--small", "250"] if TEST else [])]
    for turn in (1, 2, 3):
        say("start data, turn", turn)
        with open(OUT / "prepare.log", "w") as log:
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        last, since, n = None, time.time(), 0
        while p.poll() is None:
            time.sleep(min(20, stall / 5))
            pics, load = len(list(Path(DATA).glob("*/*.jpg"))), sum(f.stat().st_blocks * 512 for f in list(Path("/tmp/zips").glob("*")) if f.is_file())
            if (pics, load) != last:
                last, since = (pics, load), time.time()
            n += 1
            if n % 6 == 0:
                say(f"data: {pics:,} pictures, {load / 1e9:.1f} GB on the way |", tail("prepare.log")[-120:])
            if time.time() - since > stall and p.poll() is None:
                os.kill(p.pid, signal.SIGABRT)                       # faulthandler prints where every thread waits
                time.sleep(3)
                os.killpg(p.pid, signal.SIGKILL)
                say("the data step HANGS", tail("prepare.log", 40))
        if p.wait() == 0:
            return say("data ready")
        say("data step failed with", p.returncode, tail("prepare.log", 25))
        for box in (DATA, "/tmp/zips"):
            shutil.rmtree(box, ignore_errors=True)
    stop("no data")


def one(k, j, index, minutes, pre=""):
    """Train, then score with one and with three looks. A smaller batch if the GPU memory is full. It continues from the last save."""
    run, size = OUT / (pre + j["name"]), j.get("size", 640)
    for batch in (j["batch"], j["batch"] * 3 // 4, j["batch"] // 2):
        step(f"{PY} -m xray_threat.train --index {index} --name {run.name} --model {j['model']} --weights {j['model']}.pt --imgsz {size} --batch {batch} "
             f"--lr {j['lr']} --steps 200000 --budget {minutes} --workers {j.get('workers', 2)} --runs {OUT}", run.name + ".log", k % gpus)
        if (run / "info.json").exists():
            break
        shutil.copy(OUT / (run.name + ".log"), OUT / f"{run.name}_failed_{batch}.log")
    for flag, t in (("", ""), ("--flips", "_flips")):
        step(f"{PY} -m xray_threat.evaluate_multi --run {run} --index {index} --imgsz {size} {flag} --out {run}/score{t}.json", f"{run.name}_eval{t}.log", k % gpus)


def together(index, minutes, pre=""):
    run = [threading.Thread(target=one, args=(k, j, index, minutes, pre)) for k, j in enumerate(JOBS)]
    [t.start() for t in run]
    while any(t.is_alive() for t in run):
        time.sleep(30 if minutes < 10 else 300)
        say(" | ".join(f"{pre}{j['name']} {tail(pre + j['name'] + '.log')[-110:]}" for j in JOBS))
        say(subprocess.run("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; uptime", shell=True, capture_output=True, text=True).stdout.replace("\n", " ; "))
    return [j["name"] for j in JOBS if not all((OUT / (pre + j["name"]) / f).exists() for f in ("last.pt", "info.json", "score.json", "score_flips.json"))]


say(subprocess.run("nproc; free -g | head -2; df -h / /kaggle/working /tmp | cat; nvidia-smi -L", shell=True, capture_output=True, text=True).stdout)
if not Path(DATA, "index.json").exists():
    get_data()
shutil.copy(Path(DATA, "info.json"), OUT / "data_info.json")
say(tail("prepare.log", 60))
subprocess.run([PY, "-c", f"from ultralytics import YOLO; [YOLO(m + '.pt') for m in {sorted({j['model'] for j in JOBS})}]"], check=True)
gpus = max(1, subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("GPU "))

rows, pick = json.loads(Path(DATA, "index.json").read_text()), []
random.Random(0).shuffle(rows)
for s in sorted({r["source"] for r in rows}):
    for split, n in (("train", 150), ("val", 60), ("test", 60)):
        pick += [r for r in rows if r["source"] == s and r["split"] == split][:n]
Path(DATA, "few.json").write_text(json.dumps(pick))
bad = together(f"{DATA}/few.json", float(os.environ.get("XTRY", 2)), "try_")
if bad:
    stop(f"the rehearsal failed for {bad}")
for j in JOBS:
    say("rehearsal", j["name"], (OUT / f"try_{j['name']}" / "info.json").read_text().replace("\n", ""))
    shutil.rmtree(OUT / f"try_{j['name']}")
say("REHEARSAL FINE")

bad = together(f"{DATA}/index.json", MIN)
say("not complete:", bad)
for j in JOBS:
    say("SCORES", j["name"], tail(j["name"] + "_eval.log", 3), tail(j["name"] + "_eval_flips.log", 3))
with zipfile.ZipFile(OUT.parent / "xray_models.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.rglob("*")):
        if f.is_file() and f.name not in ("state.pt", "state.tmp"):
            z.write(f, f.relative_to(OUT))
say("ZIP", round((OUT.parent / "xray_models.zip").stat().st_size / 1e6, 1), "MB", zipfile.ZipFile(OUT.parent / "xray_models.zip").testzip() or "zip is fine")
say("ALL DONE")

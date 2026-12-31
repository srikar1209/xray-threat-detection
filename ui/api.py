"""Screening API.   uvicorn ui.api:app --port 8000   then open http://127.0.0.1:8000/docs

  POST /predict    check one bag
  POST /feedback   an officer says what was really in the bag (saved for the next training)
  GET  /stats      what the service has seen: decisions, speed, pictures from unknown scanners
  GET  /health
"""
import json
import os
import threading
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from xray_threat.inspector import Inspector

MAX_BYTES, MAX_SIDE = 10 * 1024 * 1024, 6000
LOG = Path(os.environ.get("XRAY_LOG", "logs"))
state: dict = {}
lock = threading.Lock()


def inspector() -> Inspector:
    with lock:
        if "model" not in state:
            state.update(model=Inspector(), seen=Counter(), ms=deque(maxlen=1000), ids=deque(maxlen=10000))
    return state["model"]


@asynccontextmanager
async def start(app):
    inspector()                         # load at start, so the first bag is not slow
    yield


app = FastAPI(title="X-ray bag screening", version="3.0", description="Research demo. Not for real screening.", lifespan=start)


@app.get("/health")
def health():
    m = inspector()
    return {"status": "ok", "classes": m.classes, "threats": sorted(m.threats), "clear_below": m.low, "alarm_above": m.high}


@app.post("/predict")
def predict(file: UploadFile = File(...), outlines: bool = True):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(415, "Could not read this file as an image")
    if max(img.shape[:2]) > MAX_SIDE or min(img.shape[:2]) < 16:
        raise HTTPException(413, "Image size is not supported")
    m, t = inspector(), time.perf_counter()
    out = m(img, outlines)
    ms = (time.perf_counter() - t) * 1000
    out |= {"id": uuid.uuid4().hex[:12], "milliseconds": round(ms, 1)}
    with lock:
        state["seen"][out["decision"]] += 1
        state["seen"]["unknown_scanner"] += out["unknown_scanner"]
        state["ms"].append(ms)
        state["ids"].append(out["id"])
    return out


class Feedback(BaseModel):
    id: str = Field(pattern=r"^[0-9a-f]{12}$")
    truth: Literal["threat", "clean"]
    note: str = Field("", max_length=500)


@app.post("/feedback")
def feedback(f: Feedback):
    inspector()
    with lock:
        if f.id not in state["ids"]:
            raise HTTPException(404, "Unknown bag id")
        LOG.mkdir(parents=True, exist_ok=True)
        with open(LOG / "feedback.jsonl", "a") as fh:
            fh.write(json.dumps({"time": round(time.time()), **f.model_dump()}) + "\n")
    return {"saved": True}


@app.get("/stats")
def stats():
    inspector()
    with lock:
        n = sum(state["seen"][k] for k in ("clear", "review", "alarm"))
        ms = sorted(state["ms"])
        return {"bags": n, **{k: state["seen"][k] for k in ("clear", "review", "alarm", "unknown_scanner")},
                "ms_median": round(ms[len(ms) // 2], 1) if ms else None, "ms_p95": round(ms[int(len(ms) * 0.95)], 1) if ms else None,
                "warning": "many pictures from an unknown scanner" if n >= 20 and state["seen"]["unknown_scanner"] / n > 0.2 else None}

from pathlib import Path

import cv2
import numpy as np
import pytest

if not all(Path("models", f).exists() for f in ("inspector.json", "segmenter.onnx", "drift.json")):
    pytest.skip("no exported model yet", allow_module_level=True)

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def own_log_folder(tmp_path, monkeypatch):
    monkeypatch.setattr("api.main.LOG", tmp_path)
    return tmp_path


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def send(img):
    return client.post("/predict", files={"file": ("a.png", png(img))})


def test_health():
    r = client.get("/health").json()
    assert r["status"] == "ok" and len(r["classes"]) == 20 and set(r["threats"]) < set(r["classes"])
    assert 0 <= r["clear_below"] <= r["alarm_above"] <= 1


def test_blank_image_does_not_alarm():
    r = send(np.full((300, 400, 3), 255, np.uint8))
    assert r.status_code == 200 and r.json()["decision"] != "alarm"


def test_photo_from_no_scanner_is_never_cleared():
    noise = np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8)
    r = send(noise).json()
    assert r["unknown_scanner"] and r["decision"] != "clear"


@pytest.mark.parametrize("path", sorted(Path("assets/examples").glob("*.*g")), ids=lambda p: p.stem)
def test_examples_give_boxes_inside_the_image(path):
    img = cv2.imread(str(path))
    r = client.post("/predict", files={"file": (path.name, path.read_bytes())}).json()
    assert r["decision"] in {"clear", "review", "alarm"} and not r["unknown_scanner"]
    for d in r["detections"]:
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 < x2 <= img.shape[1] + 0.1 and 0 <= y1 < y2 <= img.shape[0] + 0.1
        assert all(0 <= x <= img.shape[1] and 0 <= y <= img.shape[0] for x, y in d["outline"])


def test_bad_file_is_rejected():
    assert client.post("/predict", files={"file": ("a.txt", b"not an image")}).status_code == 415
    assert client.post("/predict", files={"file": ("a.png", b"")}).status_code == 415


def test_feedback_is_saved_only_for_known_bags(own_log_folder):
    bag = send(np.full((300, 400, 3), 255, np.uint8)).json()["id"]
    assert client.post("/feedback", json={"id": bag, "truth": "clean"}).json() == {"saved": True}
    assert bag in (own_log_folder / "feedback.jsonl").read_text()
    assert client.post("/feedback", json={"id": "0" * 12, "truth": "clean"}).status_code == 404
    assert client.post("/feedback", json={"id": "../x", "truth": "clean"}).status_code == 422


def test_stats_count_bags():
    n = client.get("/stats").json()["bags"]
    send(np.full((300, 400, 3), 255, np.uint8))
    assert client.get("/stats").json()["bags"] == n + 1

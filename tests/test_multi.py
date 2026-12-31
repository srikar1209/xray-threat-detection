"""Tests for the six-scanner part."""
import numpy as np
import pytest

from xray_threat.bagcrop import bag_window, cut, from_window, to_window
from xray_threat.drift import DriftCheck, describe
from xray_threat.taxonomy import ANNOTATED, CLASSES, LABELS, SOURCES, THREATS


def bag(color=(255, 255, 255)):
    img = np.full((300, 500, 3), color, np.uint8)
    img[100:200, 200:350] = (60, 120, 200)
    return img


@pytest.mark.parametrize("color", [(255, 255, 255), (230, 240, 180), (114, 114, 114)])
def test_window_holds_the_bag_and_cuts_the_rest(color):
    x1, y1, x2, y2 = bag_window(bag(color))
    assert x1 <= 0.4 and y1 <= 1 / 3 and x2 >= 0.7 and y2 >= 2 / 3
    assert (x2 - x1) * (y2 - y1) < 0.35


def test_empty_picture_gives_the_full_window():
    assert bag_window(np.full((100, 100, 3), 255, np.uint8)) == [0.0, 0.0, 1.0, 1.0]


def test_window_round_trip():
    win, box = [0.2, 0.1, 0.7, 0.9], [0.3, 0.3, 0.5, 0.6]
    assert np.allclose(from_window(to_window(box, win), win), box)
    assert cut(bag(), win).shape[:2] == (240, 250)


def test_every_label_has_a_class():
    assert set(LABELS) == set(SOURCES) == set(ANNOTATED)
    for m in LABELS.values():
        assert set(m.values()) <= set(CLASSES)
    assert set().union(*ANNOTATED.values()) == set(CLASSES)
    assert set(THREATS) < set(CLASSES)


def test_blocks_keep_the_same_bag_together():
    from xray_threat.multi_data import block_of, pair_id, resplit

    assert pair_id("P0012_OL.png") == pair_id("P0012_SD.png")
    assert block_of("dvxray", "P0012.png") == block_of("dvxray", "P0019.png")
    rows = [{"group": f"P{i:05d}", "split": "train" if i % 3 else "test"} for i in range(1000)]
    out = resplit(rows, "sixray")
    where = {}
    for r in out:
        where.setdefault(block_of("sixray", r["group"]), set()).add(r["split"])
    assert all(len(v) == 1 for v in where.values())
    assert {r["split"] for r in out} == {"train", "val", "test"}


def test_drift_check_notices_another_look():
    rng = np.random.default_rng(0)
    normal = np.stack([describe(np.clip(bag() + rng.normal(0, 6, (300, 500, 3)), 0, 255).astype(np.uint8)) for _ in range(60)])
    d = DriftCheck.fit(normal, np.array(["a"] * 60))
    d = DriftCheck.from_json(d.to_json())
    grey = np.repeat(bag().mean(2, keepdims=True), 3, 2).astype(np.uint8)
    assert (d.distance(normal) > d.limit).mean() < 0.05
    assert d.distance(describe(grey))[0] > d.limit


def test_two_view_scores():
    pytest.importorskip("torch")
    from xray_threat.bags import alarms_at, auc

    y, s = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    assert auc(y, s) == pytest.approx(0.75)
    assert auc(y, np.ones(4)) == pytest.approx(0.5)
    assert alarms_at(y, s, 1.0) == (0.5, 0.35)


def test_partial_labels_do_not_punish_unknown_classes():
    """The heart of the training: an unlabelled phone in a SIXray bag must not count as background."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from xray_threat.train import build, make_loss, to32

    torch.manual_seed(0)
    model = build(None)
    model.train()
    x = torch.rand(2, 3, 64, 64)
    batch = {"cls": torch.tensor([0.0]), "bboxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]]), "batch_idx": torch.tensor([0.0]),
             "source": torch.tensor([SOURCES.index("sixray")] * 2), "clean": torch.tensor([False, False])}
    grad = {}
    for partial in (True, False):
        preds = to32(model(x))
        preds["scores"].retain_grad()
        make_loss(model, partial)(preds, batch)[0].sum().backward()
        grad[partial] = preds["scores"].grad.abs().sum((0, 2))
    phone, gun = CLASSES.index("Phone"), CLASSES.index("Gun")
    assert grad[True][phone] == 0 and grad[False][phone] > 0
    assert grad[True][gun] > 0


def test_clean_bags_punish_every_threat_but_not_phones():
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from xray_threat.train import build, make_loss, to32

    torch.manual_seed(0)
    model = build(None).train()
    x = torch.rand(1, 3, 64, 64)
    grad = {}
    for clean in (True, False):
        preds = to32(model(x))
        preds["scores"].retain_grad()
        batch = {"cls": torch.zeros(0), "bboxes": torch.zeros(0, 4), "batch_idx": torch.zeros(0),
                 "source": torch.tensor([SOURCES.index("dvxray")]), "clean": torch.tensor([clean])}
        make_loss(model, True)(preds, batch)[0].sum().backward()
        grad[clean] = preds["scores"].grad.abs().sum((0, 2))
    bullet, phone, gun = (CLASSES.index(c) for c in ("Bullet", "Phone", "Gun"))      # DvXray never labels bullets or phones
    assert grad[False][bullet] / grad[True][bullet] == pytest.approx(0.25, rel=0.02)      # clean: full penalty, else a small one
    assert grad[True][phone] == 0 and grad[False][gun] > 0


def test_pasted_item_does_not_teach_the_model_to_shout_everywhere():
    """A lighter pasted into a SIXray bag: at the lighter the score must go up, everywhere else in the bag it must go down.
    Without the second part the model shouted "lighter" in 97% of the SIXray bags."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from xray_threat.train import build, make_loss, to32

    torch.manual_seed(0)
    model, lighter = build(None).train(), CLASSES.index("Lighter")
    batch = {"cls": torch.tensor([float(lighter)]), "bboxes": torch.tensor([[0.3, 0.3, 0.2, 0.2]]), "batch_idx": torch.tensor([0.0]),
             "source": torch.tensor([SOURCES.index("sixray")]), "clean": torch.tensor([False])}
    for rare, punished in ((0.25, True), (0.0, False)):
        preds = to32(model(torch.rand(1, 3, 128, 128)))
        preds["scores"].retain_grad()
        make_loss(model, True, rare=rare)(preds, batch)[0].sum().backward()
        g = preds["scores"].grad[0, lighter]
        assert (g < 0).any() and bool((g > 0).sum() > 100) == punished


def test_training_order_is_the_same_after_a_restart():
    torch = pytest.importorskip("torch")  # noqa: F841
    from xray_threat.loader import sampling_weights

    rows = [{"source": s, "objects": [{"label": ANNOTATED[s][0]}]} for s in SOURCES for _ in range(10)]
    w = sampling_weights(rows)
    a, b = (np.random.default_rng(0).choice(len(rows), 50, p=w) for _ in range(2))
    assert (a == b).all() and w.sum() == pytest.approx(1)


def test_download_waits_when_the_server_asks(monkeypatch):
    """After "too many requests" everybody waits as long as the server says, then goes on."""
    import time
    import types

    requests = pytest.importorskip("requests")

    from xray_threat.multi_data import Polite

    calls, naps, now = [], [], [1000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda s: (naps.append(s), now.__setitem__(0, now[0] + s)))

    def fake(url, **kw):
        calls.append(now[0])
        busy = len(calls) == 1
        return types.SimpleNamespace(status_code=429 if busy else 200, headers={"RateLimit": '"resolvers";r=0;t=225'} if busy else {})

    monkeypatch.setattr(requests, "get", fake)
    assert Polite().get("x").status_code == 200
    assert calls[1] - calls[0] >= 225
    monkeypatch.setattr(requests, "get", lambda url, **kw: types.SimpleNamespace(status_code=404, headers={}))
    with pytest.raises(RuntimeError, match="404"):
        Polite().get("gone")


def test_slow_connection_is_replaced_and_the_file_is_complete(monkeypatch, tmp_path):
    import types

    requests = pytest.importorskip("requests")

    from xray_threat import multi_data as m

    data, clock, asked = np.random.default_rng(0).integers(0, 256, 5_000_000, np.uint8).tobytes(), [0.0], []
    monkeypatch.setattr(m.time, "time", lambda: clock[0])
    monkeypatch.setattr(m.time, "sleep", lambda s: None)

    class Answer:
        status_code = 206

        def __init__(self, a, b):
            self.a, self.b, self.headers = a, b, {"Content-Range": f"bytes 0-0/{len(data)}"}
            asked.append((a, b))
            self.kind = len(asked)

        def __enter__(self):
            return self

        def __exit__(self, *x):
            return False

        def iter_content(self, n):
            for k in range(self.a, self.b + 1, 200_000):
                clock[0] += 20 if self.kind == 2 else 0.01                 # the first real connection is very slow
                if self.kind == 3 and k > self.a + 400_000:
                    raise requests.ConnectionError("cut")                  # the next one breaks in the middle
                yield data[k:min(k + 200_000, self.b + 1)]

    def get(url, headers=None, **kw):
        a, b = map(int, headers["Range"][6:].split("-"))
        return Answer(a, b)

    monkeypatch.setattr(m, "WEB", types.SimpleNamespace(get=get))
    f = m.fetch_file("x", tmp_path / "a.zip", piece=2_000_000, lines=1)
    assert f.read_bytes() == data and not list(tmp_path.glob("*.part"))
    assert asked[2][0] > asked[1][0] and asked[3][0] > asked[2][0]          # continued at the same place, not from the start

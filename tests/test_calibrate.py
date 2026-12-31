import pytest
import numpy as np

pytest.importorskip("scipy")          # not in the small install for the API
from xray_threat.calibrate import sigmoid
from xray_threat.metrics import expected_calibration_error
from xray_threat.rare_items import CLASSES
from xray_threat.rare_items.calibrate import Calibrator, bag_scores, threshold_at_recall


def fake(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, n)
    y = rng.random(n) < sigmoid(z)            # true chance
    lab = np.array(CLASSES)[rng.integers(0, len(CLASSES), n)]
    return sigmoid(3 * z), lab, y             # the model is 3x too sure


def test_temperature_recovers_overconfidence():
    s, l, y = fake()
    cal = Calibrator.fit("temperature", s, l, y)
    assert 2.6 < cal.params["T"] < 3.4
    assert expected_calibration_error(cal(s, l), y) < 0.5 * expected_calibration_error(s, y)


def test_temperature_keeps_the_order():
    """So it can never change the false alarm rate at a fixed recall."""
    s, l, y = fake()
    cal = Calibrator.fit("temperature", s, l, y)
    assert (np.argsort(cal(s, l), kind="stable") == np.argsort(s, kind="stable")).mean() > 0.99


def test_bag_scores_split_threat_and_rest():
    gts = {"a": {"boxes": [[0, 0, 10, 10]], "labels": ["Gun"]}}
    preds = {"a": {"boxes": [[0, 0, 10, 10], [50, 50, 60, 60]], "scores": [0.9, 0.4], "labels": ["Gun", "Knife"]}}
    hit, other = bag_scores(preds, gts, Calibrator("none", {}))
    assert hit[0] == 0.9 and other[0] == 0.4


def test_threshold_at_recall():
    hit = np.linspace(0, 1, 101)
    t = threshold_at_recall(hit, 0.9)
    assert (hit >= t).mean() >= 0.9

import numpy as np

from xray_threat.fusion import fuse, unflip


def one(box, score, label="Gun"):
    return {"boxes": [box], "scores": [score], "labels": [label]}


def test_unflip_is_the_inverse_of_a_flip():
    # a box at x 10..30 in a 100 wide image sits at 70..90 after a left-right flip
    assert unflip([[70, 5, 90, 15]], 1, 100, 50).tolist() == [[10, 5, 30, 15]]
    assert unflip([[10, 35, 30, 45]], 0, 100, 50).tolist() == [[10, 5, 30, 15]]


def test_box_seen_in_all_views_keeps_its_score():
    r = fuse([one([0, 0, 10, 10], 0.9)] * 3)
    assert len(r["scores"]) == 1 and abs(r["scores"][0] - 0.9) < 1e-6


def test_box_seen_once_loses_two_thirds():
    empty = {"boxes": [], "scores": [], "labels": []}
    assert abs(fuse([one([0, 0, 10, 10], 0.9), empty, empty])["scores"][0] - 0.3) < 1e-6


def test_different_classes_do_not_merge():
    r = fuse([one([0, 0, 10, 10], 0.9), one([0, 0, 10, 10], 0.9, "Knife")])
    assert sorted(r["labels"]) == ["Gun", "Knife"]
    assert np.allclose(r["scores"], 0.45)


def test_tidy_hides_repeat_boxes_but_keeps_other_items():
    from xray_threat.detector import tidy

    items = [{"label": "Gun", "probability": 0.9, "box": [0, 0, 100, 100]},
             {"label": "Gun", "probability": 0.4, "box": [0, 0, 60, 60]},          # part of the same gun
             {"label": "Knife", "probability": 0.3, "box": [2, 2, 100, 100]},      # same outline, other name
             {"label": "Knife", "probability": 0.3, "box": [80, 80, 200, 200]}]    # a different item
    assert [d["box"][0] for d in tidy(items)] == [0, 80]

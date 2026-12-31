import numpy as np

from xray_threat.datasets import make_groups
from xray_threat.rare_items import CLASSES, RARE, UNSEEN
from xray_threat.rare_items.data import make_splits, yolo_line

CFG = {"val_per_class": 10, "test_common": 20, "train_common": 40, "train_rare": 15}


def fake(n=100):
    records = []
    for label in CLASSES + UNSEEN:
        for _ in range(n):
            records.append({"id": len(records), "label": label, "objects": []})
    feats = np.random.default_rng(0).normal(size=(len(records), 64))
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    return records, feats


def test_splits_do_not_share_images_or_groups():
    records, feats = fake()
    groups = make_groups(records, feats, 5, 0.95)
    s = make_splits(records, groups, CFG, 0)
    names = list(s)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(s[a]) & set(s[b])
            assert not {groups[k] for k in s[a]} & {groups[k] for k in s[b]}


def test_unseen_classes_never_reach_training():
    records, feats = fake()
    s = make_splits(records, make_groups(records, feats, 5, 0.95), CFG, 0)
    for part in ("train", "val", "test"):
        assert not any(records[i]["label"] in UNSEEN for i in s[part])
    assert {records[i]["label"] for i in s["unseen"]} == set(UNSEEN)


def test_rare_quota():
    records, feats = fake()
    s = make_splits(records, make_groups(records, feats, 5, 0.95), CFG, 0)
    for c in RARE:
        assert sum(records[i]["label"] == c for i in s["train"]) == 15


def test_near_duplicates_are_grouped():
    records, feats = fake()
    feats[150] = feats[10]                         # same picture, different place and class
    g = make_groups(records, feats, 5, 0.95)
    assert g[150] == g[10]


def test_yolo_line():
    assert yolo_line("Gun", [10, 20, 30, 60], 100, 100) == "0 0.200000 0.400000 0.200000 0.400000"

import contextlib
import io

import numpy as np
import pytest

from xray_threat.metrics import (average_precision, expected_calibration_error, iou_matrix, match,
                                 threshold_for_fp_rate)


def test_iou_known_values():
    m = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(m, [[1.0, 1 / 3, 0.0]])


def test_second_box_on_same_item_is_false_positive():
    gts = {"a": {"boxes": [[0, 0, 10, 10]], "labels": ["Gun"]}}
    preds = {"a": {"boxes": [[0, 0, 10, 10], [0, 0, 10, 9]], "scores": [0.9, 0.8], "labels": ["Gun", "Gun"]}}
    _, tp, n = match(preds, gts, "Gun", 0.5)
    assert n == 1 and tp.tolist() == [True, False]


def random_case(seed):
    rng = np.random.default_rng(seed)
    gts, preds = {}, {}
    for i in range(1, 41):
        n = rng.integers(0, 4)
        xy, wh = rng.uniform(0, 80, (n, 2)), rng.uniform(5, 40, (n, 2))
        gt = np.hstack([xy, xy + wh])
        gts[str(i)] = {"boxes": gt.tolist(), "labels": ["Gun"] * n}
        near = gt + rng.normal(0, 4, gt.shape)
        near[:, 2:] = np.maximum(near[:, 2:], near[:, :2] + 1)     # keep boxes valid
        k = rng.integers(0, 3)
        fxy = rng.uniform(0, 80, (k, 2))
        boxes = np.vstack([near, np.hstack([fxy, fxy + rng.uniform(5, 40, (k, 2))])])
        preds[str(i)] = {"boxes": boxes.tolist(), "scores": rng.permutation(1000)[:n + k] / 1000 + i / 1e5,
                         "labels": ["Gun"] * (n + k)}
        preds[str(i)]["scores"] = preds[str(i)]["scores"].tolist()
    return preds, gts


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("thr", [0.5, 0.75])
def test_ap_matches_pycocotools(seed, thr):
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    preds, gts = random_case(seed)
    xywh = lambda b: [b[0], b[1], b[2] - b[0], b[3] - b[1]]
    anns, dets = [], []
    for img, g in gts.items():
        for b in g["boxes"]:
            w = xywh(b)
            anns.append({"id": len(anns) + 1, "image_id": int(img), "category_id": 1, "bbox": w,
                         "area": w[2] * w[3], "iscrowd": 0})
        for b, s in zip(preds[img]["boxes"], preds[img]["scores"]):
            dets.append({"image_id": int(img), "category_id": 1, "bbox": xywh(b), "score": s})
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = {"info": {}, "images": [{"id": int(i)} for i in gts], "annotations": anns,
                        "categories": [{"id": 1, "name": "Gun"}]}
        coco.createIndex()
        e = COCOeval(coco, coco.loadRes(dets), "bbox")
        e.params.iouThrs = np.array([thr])
        e.params.areaRng, e.params.areaRngLbl = [[0, 1e10]], ["all"]
        e.evaluate()
        e.accumulate()
    theirs = e.eval["precision"][0, :, 0, 0, -1].mean()
    assert average_precision(preds, gts, "Gun", thr) == pytest.approx(theirs, abs=1e-6)


def test_threshold_respects_false_positive_budget():
    preds, gts = random_case(1)
    t = threshold_for_fp_rate(preds, gts, ["Gun"], 0.1)
    s, tp, _ = match(preds, gts, "Gun", 0.5)
    assert (~tp[s >= t]).sum() <= 0.1 * len(gts)


def test_ece():
    assert expected_calibration_error([1.0, 1.0], [1, 1]) == 0
    assert expected_calibration_error([0.95] * 10, [1, 0] * 5) == pytest.approx(0.45)

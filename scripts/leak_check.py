"""Is a good score real, or did the model see almost the same bag in training?

For every test bag, find the most similar training bag (small grey pictures of the cut-out bag, 32 x 32).
Then score the test bags in groups: the ones that look least like anything in training, and the ones that look most alike.
If the score were made by copies, it would fall hard on the first group.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
from xray_threat.evaluate_multi import score  # noqa: E402
from xray_threat.loader import load_index  # noqa: E402

N = 32


def thumb(path):
    cv2.setNumThreads(1)
    return cv2.resize(cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_4), (N, N), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def detail(pair):
    """How well do the fine lines of two bags fit on each other? Small shifts and mirror images are allowed."""
    cv2.setNumThreads(1)
    a, b = (cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_2), (112, 112), interpolation=cv2.INTER_AREA).astype(np.float32) for p in pair)
    a, b = a - cv2.GaussianBlur(a, (0, 0), 4), b - cv2.GaussianBlur(b, (0, 0), 4)
    return max(float(cv2.matchTemplate(np.ascontiguousarray(v), a[10:-10, 10:-10], cv2.TM_CCOEFF_NORMED).max()) for v in (b, b[:, ::-1], b[::-1]))


def fine_check(pairs):
    with ProcessPoolExecutor() as ex:
        return list(ex.map(detail, pairs, chunksize=200))


def main(run):
    cache = Path("runs/v3/thumbs.npy")
    rows = load_index()
    if not cache.exists():
        with ProcessPoolExecutor() as ex:
            np.save(cache, np.stack(list(ex.map(thumb, [r["path"] for r in rows], chunksize=500))))
    F = np.load(cache)
    F -= F.mean(1, keepdims=True)
    F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-6
    split = np.array([r["split"] for r in rows])
    train, test = np.where(split == "train")[0], np.where(split == "test")[0]
    near, who = np.zeros(len(test)), np.zeros(len(test), int)
    for k in range(0, len(test), 500):
        A = F[test[k:k + 500]].reshape(-1, N, N)
        for view in (A, A[:, :, ::-1], A[:, ::-1]):                            # mirror images count too
            c = view.reshape(len(A), -1) @ F[train].T
            j = c.argmax(1)
            v = c[np.arange(len(A)), j]
            better = v > near[k:k + 500]
            near[k:k + 500] = np.where(better, v, near[k:k + 500])
            who[k:k + 500] = np.where(better, train[j], who[k:k + 500])
    T, P = [rows[i] for i in test], json.loads((Path(run) / "pred_test.json").read_text())
    src = np.array([r["source"] for r in T])
    rep = {"test_bags": len(T), "similarity_median": round(float(np.median(near)), 3), "groups": {}}
    order = np.zeros(len(T))
    for s in sorted(set(src)):                                                  # thirds inside each scanner
        i = np.where(src == s)[0]
        order[i[np.argsort(near[i])]] = np.arange(len(i)) / len(i)
    for name, a, b in (("least alike", 0, 1 / 3), ("middle", 1 / 3, 2 / 3), ("most alike", 2 / 3, 1.01)):
        i = np.where((order >= a) & (order < b))[0]
        q = score([T[k] for k in i], [P[k] for k in i], full=False)
        rep["groups"][name] = {"bags": len(i), "similarity": round(float(np.median(near[i])), 3), "mAP50": q["mean_over_scanners_mAP50"],
                               "by_scanner": {s: v["mAP50"] for s, v in q["scanners"].items()}}
    # The hardest test: leave out every test bag that could be a second scan of a training bag, and score the rest.
    fine = np.array(fine_check([(T[k]["path"], rows[who[k]]["path"]) for k in range(len(T))]))
    odd = (near > 0.93) | (fine > 0.7)
    q = lambda keep: score([T[k] for k in np.where(keep)[0]], [P[k] for k in np.where(keep)[0]], full=False)["mean_over_scanners_mAP50"]
    rep |= {"suspicious_bags": int(odd.sum()), "mAP50_all": q(odd >= 0), "mAP50_without_suspicious": q(~odd)}
    Path("results/leak_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    tiles = []                                                                  # the most similar pairs, to look at
    for s in sorted(set(src)):
        i = np.where(src == s)[0]
        for k in i[np.argsort(-near[i])][:3]:
            a, b = (cv2.resize(cv2.imread(p), (200, 150)) for p in (T[k]["path"], rows[who[k]]["path"]))
            t = np.hstack([a, b])
            cv2.putText(t, f"{s} {near[k]:.3f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1, cv2.LINE_AA)
            tiles.append(t)
    cv2.imwrite("runs/most_alike.png", np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]))


if __name__ == "__main__":
    main(sys.argv[1])

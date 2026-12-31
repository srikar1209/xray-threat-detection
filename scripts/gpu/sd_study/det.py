# X-ray threat detection, GPU run: six scanners, YOLO11s at 640 px, partial-label loss.
import json, re, random, time, zipfile, math, sys, os, base64, zlib
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace as NS
import cv2, numpy as np, requests, torch

CL = [
    "Gun",
    "Bullet",
    "Knife",
    "Scissors",
    "Wrench",
    "Pliers",
    "Hammer",
    "Screwdriver",
    "Baton",
    "Handcuffs",
    "Dart",
    "Firework",
    "Sprayer",
    "Lighter",
    "Powerbank",
    "Liquid",
    "Laptop",
    "Phone",
    "Tablet",
    "Cosmetic",
]
IX = {c: i for i, c in enumerate(CL)}
LB = {
    "pidray": {
        **{c: c for c in "Gun Bullet Knife Wrench Pliers Scissors Hammer Sprayer Powerbank Lighter Baton".split()},
        "HandCuffs": "Handcuffs",
    },
    "sixray": {c: c for c in "Gun Knife Wrench Pliers Scissors".split()},
    "opixray": {
        "Folding_Knife": "Knife",
        "Straight_Knife": "Knife",
        "Utility_Knife": "Knife",
        "Multi-tool_Knife": "Knife",
        "Scissor": "Scissors",
    },
    "clcxray": {
        "blade": "Knife",
        "dagger": "Knife",
        "knife": "Knife",
        "SwissArmyKnife": "Knife",
        "scissors": "Scissors",
        "SprayCans": "Sprayer",
        "Cans": "Liquid",
        "CartonDrinks": "Liquid",
        "GlassBottle": "Liquid",
        "PlasticBottle": "Liquid",
        "Tin": "Liquid",
        "VacuumCup": "Liquid",
    },
    "dvxray": {
        "Gun": "Gun",
        "Knife": "Knife",
        "Razor_blade": "Knife",
        "Saw_blade": "Knife",
        "Scissors": "Scissors",
        "Wrench": "Wrench",
        "Pliers": "Pliers",
        "Hammer": "Hammer",
        "Screwdriver": "Screwdriver",
        "Bat": "Baton",
        "Dart": "Dart",
        "Fireworks": "Firework",
        "Pressure_vessel": "Sprayer",
        "Lighter": "Lighter",
        "Battery": "Powerbank",
    },
    "hixray": {
        "Portable_Charger_1": "Powerbank",
        "Portable_Charger_2": "Powerbank",
        "Water": "Liquid",
        "Laptop": "Laptop",
        "Mobile_Phone": "Phone",
        "Tablet": "Tablet",
        "Cosmetic": "Cosmetic",
        "Nonmetallic_Lighter": "Lighter",
    },
}
SRC = list(LB)
SHARE = dict(pidray=0.20, sixray=0.14, opixray=0.12, clcxray=0.13, dvxray=0.26, hixray=0.15)
HF = "https://huggingface.co/datasets/FrenchCastle/xray-baggages-customs/resolve/main/"
PH = "https://huggingface.co/datasets/Voxel51/PIDray/resolve/main/"
REM = dict(sixray="sixray_yolo_subset", opixray="opixray", clcxray="clcxray", dvxray="dvxray", hixray="hixray")
CRC = dict(sixray=138252532, opixray=313433772, clcxray=1330567342, dvxray=1241615855, hixray=3301451062)
V1 = "c-o~?I}(C06oj#$aySA<;VK@(LMJ(ya0E*W3vNJ4X85ehLm+_%0Zo<9%Vyv1CJ6o+Q3x86RtccC>thJyDVk~HQNCyrHg4sKaPuQ%l0~)fAebjwr{sjPvn$TPlgM<dAo`JtN>q>%X+@19L+$otv?`LJFIFrAAn)GBBRLbRwD@U^f(TUotJz?WYlPkv+6X;)kNoP(jcB$GlH8%a>FtO7EQA%D?PD+gJOT~JO(@2C$>L)nSNJ8#q(I-i+DqlA;fdeucqL>pDbno9bZ^)}rB=W1lxF6y(b-N{Y+hURd7nQYx6^t"
V2 = "c-pN~OA>=141G=)UG@kZ#iQxbxJi2icDi7iTEGB93{0nQfeeQDK9Pu4V5STYOkraI5buB+(ffF8$AQB_{y`#ku9V-~nRKkU)4$=&cYOf@>8OrhoXkB;sb}CD$wtTB>J}o7+9j;1G;=aKQLYf0w>q!msKMc<sgNBj*q{o__oB=Fh12Lo(b}BBY1p2fKpVrS9|kD99I5q&IEg8#RNh|3%qH~5E&Y`0t$jr7s_1bcVINg1!`a>$nn2CXK+Apr5a7y="
V1 = V1.replace("\`", chr(96))
V2 = V2.replace("\`", chr(96))
bits = lambda s: set(
    np.where(np.unpackbits(np.frombuffer(zlib.decompress(base64.b85decode(s)), np.uint8))[:9482])[0].tolist()
)
R = "/tmp/c/data"
SIDE = 704


def window(img, pad=0.03):
    h, w = img.shape[:2]
    s = 160 / max(h, w)
    a = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA).astype(np.int16)
    e = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    m = (np.minimum(np.abs(a - np.median(e, 0)).max(2), np.abs(a - 255).max(2)) > 14).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((3, 3), np.uint8)))
    b = [q for q in st[1:] if q[4] >= 14 and min(q[2], q[3]) >= 3]
    if not b:
        return [0.0, 0.0, 1.0, 1.0]
    H, W = m.shape
    x1, y1 = min(q[0] for q in b) / W, min(q[1] for q in b) / H
    x2, y2 = max(q[0] + q[2] for q in b) / W, max(q[1] + q[3] for q in b) / H
    if (x2 - x1) * (y2 - y1) < 0.02:
        return [0.0, 0.0, 1.0, 1.0]
    return [max(0.0, x1 - pad), max(0.0, y1 - pad), min(1.0, x2 + pad), min(1.0, y2 + pad)]


def thumb(im):
    return (
        cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (24, 24), interpolation=cv2.INTER_AREA)
        .astype(np.float32)
        .ravel()
    )


def finish(im, out):
    w = window(im)
    h, W = im.shape[:2]
    t = thumb(im)
    c = im[
        int(w[1] * h) : max(int(w[1] * h) + 8, round(w[3] * h)), int(w[0] * W) : max(int(w[0] * W) + 8, round(w[2] * W))
    ]
    s = SIDE / max(c.shape[:2])
    if s < 1:
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(out, c, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return w, t


def job(a):
    z, fs = a
    cv2.setNumThreads(1)
    Z = zipfile.ZipFile(z)
    return [finish(cv2.imdecode(np.frombuffer(Z.read(f), np.uint8), 1), o) for f, o in fs]


pair = lambda f: re.sub(r"_(OL|SD)\.", ".", f)


def choose(s, im, an, rng):
    if s == "dvxray":
        t = {pair(i["file_name"]) for i in im if i["id"] in an}
        c = sorted({pair(i["file_name"]) for i in im} - t)
        k = t | set(rng.sample(c, 5000))
        return [i for i in im if pair(i["file_name"]) in k]
    if s == "hixray":
        ra = {
            k
            for k, v in an.items()
            if any(a["attributes"]["original_label"] in ("Nonmetallic_Lighter", "Water") for a in v)
        }
        tr = [i for i in im if i["split"] == "train"]
        a, b = [i for i in tr if i["id"] in ra], [i for i in tr if i["id"] not in ra]
        return a + rng.sample(b, max(0, 11000 - len(a))) + rng.sample([i for i in im if i["split"] == "test"], 2000)
    return im


def block(s, g):
    n = re.search(r"\d+", g)
    if s == "sixray":
        return f"{int(n.group())//25}"
    if s == "dvxray":
        return f"{g[0]}{int(n.group())//10}"
    t = re.match(r"(\d+)_(\d+)_", g)
    return f"{t.group(1)}{int(t.group(2))//10}" if t else g


def resplit(rows, s, val=0.08, test=0.12):
    B = defaultdict(list)
    [B[block(s, r["group"])].append(r) for r in rows]
    names = sorted(B)
    random.Random(0).shuffle(names)
    if s == "sixray":
        val, test = 0.10, 0.18
    goal, got, out = {"val": val * len(rows), "test": test * len(rows)}, Counter(), []
    for b in names:
        k = next((k for k in ("test", "val") if got[k] < goal[k]), "train")
        got[k] += len(B[b])
        out += [{**r, "split": k} for r in B[b] if not (s == "sixray" and k != "train" and r["split"] == "train")]
    return out


def inwin(b, w):
    return [float(np.clip((b[i] - w[i % 2]) / (w[2 + i % 2] - w[i % 2]), 0, 1)) for i in range(4)]


def pidray():
    d = f"{R}/pid"
    os.makedirs(d, exist_ok=True)
    S = requests.get(PH + "samples.json", timeout=120).json()["samples"]
    S.sort(key=lambda s: s["filepath"].split("/")[-1])
    keep, v1 = bits(V2), bits(V1)
    assert len(keep) == 7792 and len(v1) == 1700 and v1 <= keep, (len(keep), len(v1), len(v1 - keep))
    loc = {}

    def get(i):
        o = f"{d}/raw{i:05d}.png"
        for k in range(8):
            if os.path.exists(o):
                break
            r = requests.get(PH + S[i]["filepath"], timeout=60)
            if r.status_code == 200:
                open(o, "wb").write(r.content)
            else:
                time.sleep(4 * (k + 1))
        q = S[i]
        w, _ = finish(cv2.imread(o), f"{d}/{i:05d}.jpg")
        ob = []
        for a, p in zip(q["detections"]["detections"], q["polylines"]["polylines"]):
            x, y, bw, bh = a["bounding_box"]
            ob.append(
                {
                    "label": LB["pidray"][a["label"]],
                    "box": inwin([x, y, x + bw, y + bh], w),
                    "poly": [inwin([*t, *t], w)[:2] for t in p["points"][0]],
                    "full": p["points"][0],
                }
            )
        return {"path": f"{d}/{i:05d}.jpg", "raw": o, "source": "pidray", "objects": ob, "id": i, "v1": i in v1}

    with ThreadPoolExecutor(12) as ex:
        r = list(ex.map(get, sorted(keep)))
    json.dump(r, open(f"{R}/pidray.json", "w"))
    print("pidray", len(r), flush=True)
    return r


def prep():
    os.makedirs(R, exist_ok=True)
    allrows = pidray() if not os.path.exists(f"{R}/pidray.json") else json.load(open(f"{R}/pidray.json"))
    srng = random.Random(0)
    for s, n in REM.items():
        t = time.time()
        coco = requests.get(HF + f"annotations/{n}_coco.json", timeout=300).json()
        an = defaultdict(list)
        [an[a["image_id"]].append(a) for a in coco["annotations"]]
        im = choose(s, coco["images"], an, random.Random(0))
        rows = []
        for i in im:
            nm = i["file_name"].split("/")[-1]
            g = {"sixray": nm.split("_jpg")[0], "dvxray": pair(nm)}.get(s, nm)
            w, h = i["width"], i["height"]
            ob = []
            for a in an.get(i["id"], []):
                x, y, bw, bh = a["bbox"]
                b = [max(0, x / w), max(0, y / h), min(1, (x + bw) / w), min(1, (y + bh) / h)]
                if b[2] - b[0] >= 0.004 and b[3] - b[1] >= 0.004:
                    ob.append({"label": LB[s][a["attributes"]["original_label"]], "box": b})
            rows.append(
                {
                    "file": i["file_name"],
                    "name": nm,
                    "group": g,
                    "split": i["split"],
                    "source": s,
                    "objects": ob,
                    "path": f"{R}/{s}/{i['id']:07d}.jpg",
                }
            )
        if s in ("sixray", "clcxray", "dvxray"):
            rows = resplit(rows, s)
        if not any(r["split"] == "val" for r in rows):
            tr = [r for r in rows if r["split"] == "train"]
            for r in srng.sample(tr, 600):
                r["split"] = "val"
        held = sorted(r["name"] for r in rows if r["split"] != "train")
        assert zlib.crc32("|".join(held).encode()) == CRC[s], s
        if s == "sixray":
            seen, k = set(), []
            for r in rows:
                if r["split"] == "train" and r["group"] in seen:
                    continue
                if r["split"] == "train":
                    seen.add(r["group"])
                k.append(r)
            rows = k
        os.makedirs(f"{R}/{s}", exist_ok=True)
        z = f"/tmp/c/{n}.zip"
        os.system(f"wget -q -c -O {z} {HF}images_{n}.zip")
        J = [(z, [(r["file"], r["path"]) for r in rows[k::64]]) for k in range(64)]
        with ProcessPoolExecutor(2) as ex:
            res = list(ex.map(job, J))
        T = [None] * len(rows)
        for k, q in enumerate(res):
            for j, (w, t2) in enumerate(q):
                r = rows[k + 64 * j]
                r["crop"] = w
                T[k + 64 * j] = t2
                for o in r["objects"]:
                    o["box"] = inwin(o["box"], w)
        F = np.stack(T)
        F -= F.mean(1, keepdims=True)
        F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-6
        tr = np.array([r["split"] == "train" for r in rows])
        near = (torch.tensor(F[tr]) @ torch.tensor(F[~tr]).T).max(1).values.numpy() > 0.95
        trr = [r for r, k in zip(rows, tr) if k]
        bad = {r["group"] for r, b in zip(trr, near) if b}
        trr = [r for r in trr if r["group"] not in bad]
        allrows += trr
        os.remove(z)
        print(s, "train", len(trr), "dropped copies", int(near.sum()), round(time.time() - t), "s", flush=True)
    json.dump(allrows, open(f"{R}/train.json", "w"))
    print("TOTAL", len(allrows), "PREP DONE", flush=True)


# ------------------------------------------------ physics paste
def cutout(img, poly, pad=3):
    p = np.round(np.array(poly)).astype(np.int32)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [p], 255)
    x, y, w, h = cv2.boundingRect(p)
    a, b, c, d = max(0, x - pad), max(0, y - pad), min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    q, m = img[b:d, a:c].copy(), m[b:d, a:c]
    q[m == 0] = 255
    return q, m


def nobg(q, m):
    i = q[m > 0].astype(np.float32)
    l = np.clip(np.percentile(i, 97, axis=0), 120, 255)
    o = np.clip(q * (255 / l), 0, 255).astype(np.uint8)
    o[m == 0] = 255
    return o


def turn(q, m, ang, sc, fl):
    if fl:
        q, m = q[:, ::-1], m[:, ::-1]
    h, w = m.shape
    c, s = abs(np.cos(np.radians(ang))) * sc, abs(np.sin(np.radians(ang))) * sc
    W, H = int(np.ceil(h * s + w * c)) + 2, int(np.ceil(h * c + w * s)) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    return cv2.warpAffine(q.copy(), M, (W, H), flags=1, borderValue=(255, 255, 255)), cv2.warpAffine(
        m.copy(), M, (W, H), flags=0, borderValue=0
    )


def bagmask(img):
    d = cv2.morphologyEx(
        (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 235).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    n, l, st, _ = cv2.connectedComponentsWithStats(d)
    ys, xs = np.where(np.isin(l, [i for i in range(1, n) if st[i, 4] > 60]))
    o = np.zeros(img.shape[:2], np.uint8)
    if len(xs) > 10:
        cv2.fillConvexPoly(o, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1)
    return o


class Bags(torch.utils.data.Dataset):
    def __init__(s, rows, order, size, seed):
        s.r, s.o, s.z, s.seed = rows, order, size, seed
        s.by = {k: np.array([i for i, r in enumerate(rows) if r["source"] == k]) for k in SRC}
        s.cut = {}
        g = np.random.default_rng(0)
        for c in ("Gun", "Bullet", "Handcuffs", "Baton", "Hammer", "Lighter"):
            ids = [i for i, r in enumerate(rows) if r["source"] == "pidray" and r["objects"][0]["label"] == c]
            for i in g.permutation(ids)[:60]:
                im = cv2.imread(rows[i]["path"])
                h, w = im.shape[:2]
                q, m = cutout(im, np.array(rows[i]["objects"][0]["poly"]) * [w, h])
                s.cut.setdefault(c, []).append((nobg(q, m), m, max(m.shape) / max(h, w)))

    def __len__(s):
        return len(s.o)

    def paste(s, img, bx, g):
        c = list(s.cut)[g.integers(len(s.cut))]
        q, m, rel = s.cut[c][g.integers(len(s.cut[c]))]
        H, W = img.shape[:2]
        q, m = turn(q, m, g.uniform(0, 360), rel * max(H, W) / max(m.shape) * g.uniform(0.7, 1.3), g.random() < 0.5)
        h, w = m.shape
        if h >= H or w >= W or (m > 0).sum() < 60:
            return img, bx
        ins = bagmask(img)
        for _ in range(5):
            x, y = int(g.integers(0, W - w)), int(g.integers(0, H - h))
            if ins[y : y + h, x : x + w][m > 0].mean() > 0.95:
                break
        else:
            return img, bx
        q = cv2.LUT(q, (255 * (np.arange(256) / 255) ** g.uniform(0.75, 1.3)).round().astype(np.uint8))
        if cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean() < 8:
            q = cv2.cvtColor(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        img = img.copy()
        img[y : y + h, x : x + w] = cv2.multiply(img[y : y + h, x : x + w], q, scale=1 / 255.0)
        ys, xs = np.where(m > 0)
        return img, np.vstack(
            [bx, [IX[c], (x + xs.min()) / W, (y + ys.min()) / H, (x + xs.max() + 1) / W, (y + ys.max() + 1) / H]]
        )

    def one(s, i, z, g, pst=True):
        r = s.r[i]
        img = cv2.imread(r["path"])
        bx = np.array([[IX[o["label"]], *o["box"]] for o in r["objects"]], float).reshape(-1, 5)
        if pst and g.random() < 0.15:
            img, bx = s.paste(img, bx, g)
        h, w = img.shape[:2]
        t = g.integers(4) if g.random() < 0.25 else 0
        sc = (min(z / h, z / w) if t % 2 == 0 else min(z / w, z / h)) * g.uniform(0.75, 1.35)
        a = np.radians(t * 90 + g.uniform(-6, 6))
        A = (
            sc
            * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            @ np.diag([-1 if g.random() < 0.5 else 1, -1 if g.random() < 0.5 else 1])
        )
        T = np.array([z / 2, z / 2]) + g.uniform(-0.1, 0.1, 2) * z - A @ [w / 2, h / 2]
        out = cv2.warpAffine(
            img,
            np.hstack([A, T[:, None]]),
            (z, z),
            flags=cv2.INTER_AREA if sc < 0.6 else cv2.INTER_LINEAR,
            borderValue=(255, 255, 255) if g.random() < 0.5 else (114, 114, 114),
        )
        if len(bx):
            x1, y1, x2, y2 = (bx[:, 1:] * [w, h, w, h]).T
            k = np.linspace(0, 2 * np.pi, 8, endpoint=False)
            q = (
                np.stack(
                    [
                        (x1 + x2)[:, None] / 2 + (x2 - x1)[:, None] / 2 * np.cos(k),
                        (y1 + y2)[:, None] / 2 + (y2 - y1)[:, None] / 2 * np.sin(k),
                    ],
                    -1,
                )
                @ A.T
                + T
            )
            b = np.concatenate([q.min(1), q.max(1)], 1)
            full = np.maximum(np.prod(b[:, 2:] - b[:, :2], 1), 1e-6)
            b = b.clip(0, z)
            ok = (np.prod(b[:, 2:] - b[:, :2], 1) / full > 0.35) & ((b[:, 2:] - b[:, :2]).min(1) > 3)
            bx = np.hstack([bx[:, :1], b / z])[ok]
        return out, bx

    def __getitem__(s, k):
        cv2.setNumThreads(1)
        g = np.random.default_rng([s.seed, k])
        i = int(s.o[k])
        src = s.r[i]["source"]
        if g.random() < 0.12:
            H = s.z // 2
            img = np.empty((s.z, s.z, 3), np.uint8)
            P = []
            for q, j in enumerate([i, *g.choice(s.by[src], 3)]):
                im, b = s.one(int(j), H, g, False)
                oy, ox = divmod(q, 2)
                img[oy * H : (oy + 1) * H, ox * H : (ox + 1) * H] = im
                P.append(np.hstack([b[:, :1], b[:, 1:] / 2 + np.array([ox, oy, ox, oy]) / 2]))
            bx = np.vstack(P)
        else:
            img, bx = s.one(i, s.z, g)
        if g.random() < 0.15:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        elif g.random() < 0.7:
            v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            x = np.arange(256)
            v = cv2.merge(
                [
                    cv2.LUT(v[..., 0], ((x + g.uniform(-9, 9)) % 180).astype(np.uint8)),
                    cv2.LUT(v[..., 1], np.clip(x * g.uniform(0.4, 1.5), 0, 255).astype(np.uint8)),
                    v[..., 2],
                ]
            )
            img = cv2.cvtColor(v, cv2.COLOR_HSV2BGR)
        if g.random() < 0.6:
            img = cv2.LUT(img, (255 * (np.arange(256) / 255) ** g.uniform(0.65, 1.5)).astype(np.uint8))
        if g.random() < 0.08:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        if g.random() < 0.08:
            img = cv2.imdecode(cv2.imencode(".jpg", img, [1, int(g.integers(35, 80))])[1], 1)
        return (
            torch.from_numpy(img[:, :, ::-1].transpose(2, 0, 1).copy()),
            torch.from_numpy(bx[:, 0]).float(),
            torch.from_numpy(np.hstack([(bx[:, 1:3] + bx[:, 3:5]) / 2, bx[:, 3:5] - bx[:, 1:3]])).float(),
            SRC.index(src),
        )


def coll(b):
    x, c, q, s = zip(*b)
    return dict(
        img=torch.stack(x),
        cls=torch.cat(c),
        bboxes=torch.cat(q),
        batch_idx=torch.cat([torch.full((len(v),), float(k)) for k, v in enumerate(c)]),
        source=torch.tensor(s),
    )


def f32(o):
    return (
        o.float()
        if torch.is_tensor(o)
        else (
            {k: f32(v) for k, v in o.items()}
            if isinstance(o, dict)
            else type(o)(f32(v) for v in o) if isinstance(o, (list, tuple)) else o
        )
    )


def train(name, arch="yolo11s", size=640, bs=32, steps=14000, lr=1e-3, partial=True, seed=0, workers=2):
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics import YOLO
    from ultralytics.utils.loss import v8DetectionLoss

    out = f"/tmp/c/out/{name}"
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    rows = json.load(open(f"{R}/train.json"))
    cnt = np.zeros(20)
    for r in rows:
        for c in {o["label"] for o in r["objects"]}:
            cnt[IX[c]] += 1
    need = np.sqrt(cnt.max() / np.maximum(cnt, 1))
    w = np.array([max((need[IX[o["label"]]] for o in r["objects"]), default=np.median(need)) for r in rows])
    sr = np.array([r["source"] for r in rows])
    for s in SRC:
        w[sr == s] *= SHARE[s] / w[sr == s].sum()
    order = np.random.default_rng(seed).choice(len(rows), steps * bs, p=w / w.sum())
    m = DetectionModel(arch + ".yaml", nc=20, verbose=False)
    m.names = dict(enumerate(CL))
    m.args = NS(box=7.5, cls=0.5, dfl=1.5)
    old = YOLO(arch + ".pt").model.float().state_dict()
    new = m.state_dict()
    fit = {k: v for k, v in old.items() if k in new and v.shape == new[k].shape}
    m.load_state_dict(fit, strict=False)
    print("copied", len(fit), "of", len(new), flush=True)
    m = m.cuda().to(memory_format=torch.channels_last).train()
    known = torch.zeros(6, 20).cuda()
    for a, s in enumerate(SRC):
        for c in set(LB[s].values()):
            known[a, IX[c]] = 1

    class L(v8DetectionLoss):
        def __init__(s, mm):
            super().__init__(mm)
            s.plain, s.bce = s.bce, s.mk

        def mk(s, p, t):
            l = s.plain(p, t)
            return l * ((known[s.src][:, None] > 0) | (t > 0)) if partial else l

        def __call__(s, p, b):
            s.src = b["source"].cuda()
            return super().__call__(p, b)

    lf = L(m)
    ema = deepcopy(m).eval().requires_grad_(False)
    d, q = [], []
    for n, p in m.named_parameters():
        if n.endswith("dfl.conv.weight"):
            p.requires_grad_(False)
        else:
            (d if p.ndim > 1 else q).append(p)
    opt = torch.optim.AdamW([dict(params=d, weight_decay=5e-4), dict(params=q, weight_decay=0.0)], lr=lr)
    wu = min(500, steps // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / wu if s < wu else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - wu) / max(1, steps - wu)))
        ),
    )
    sc = torch.amp.GradScaler("cuda")
    st = 0
    if os.path.exists(out + "/state.pt"):
        S = torch.load(out + "/state.pt", weights_only=False)
        m.load_state_dict(S["m"])
        ema.load_state_dict(S["e"])
        opt.load_state_dict(S["o"])
        sch.load_state_dict(S["s"])
        sc.load_state_dict(S["c"])
        st = S["st"]
        print("continue", st)
    ds = Bags(rows, order[st * bs :], size, seed * 1000003 + st)
    T0 = time.time()
    av = None
    for b in torch.utils.data.DataLoader(
        ds, bs, num_workers=workers, collate_fn=coll, drop_last=True, pin_memory=True, prefetch_factor=4
    ):
        x = b["img"].cuda(non_blocking=True).to(memory_format=torch.channels_last).float() / 255
        with torch.autocast("cuda", dtype=torch.float16):
            p = m(x)
        l, pt = lf(f32(p), b)
        opt.zero_grad(set_to_none=True)
        sc.scale(l.sum()).backward()
        sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        sc.step(opt)
        sc.update()
        sch.step()
        st += 1
        k = 0.9998 * (1 - math.exp(-st / 1500))
        with torch.no_grad():
            for e, v in zip(ema.state_dict().values(), m.state_dict().values()):
                if e.dtype.is_floating_point:
                    e.mul_(k).add_(v.detach(), alpha=1 - k)
        if st % 50 == 0:
            n = np.array([float(v) for v in pt.values()])
            av = n if av is None else 0.8 * av + 0.2 * n
            if st % 200 == 0:
                print(
                    f"{name} step {st}/{steps} box {av[0]:.3f} cls {av[1]:.3f} dfl {av[2]:.3f} {(time.time()-T0)/60:.1f} min",
                    flush=True,
                )
        if st % 1000 == 0 or st == steps:
            torch.save(
                dict(
                    m=m.state_dict(),
                    e=ema.state_dict(),
                    o=opt.state_dict(),
                    s=sch.state_dict(),
                    c=sc.state_dict(),
                    st=st,
                ),
                out + "/state.pt",
            )
            torch.save(
                {k: (v.half() if v.dtype.is_floating_point else v).cpu() for k, v in ema.state_dict().items()},
                out + f"/{name}.pt",
            )
    json.dump(
        dict(
            name=name,
            arch=arch,
            size=size,
            steps=steps,
            batch=bs,
            samples=steps * bs,
            train_images=len(rows),
            partial=partial,
            seed=seed,
            minutes=round((time.time() - T0) / 60, 1),
            gpu=torch.cuda.get_device_name(0),
        ),
        open(out + "/info.json", "w"),
    )
    print(name, "TRAIN DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    else:
        train(sys.argv[2], **json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})

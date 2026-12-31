# Last GPU jobs: fair test of the big model, diffusion study with 3 seeds, partial-label test.
import sys

sys.path.insert(0, "/tmp/c")
import det
from det import *
import glob

B = {
    "v1val": "c-muNAPzA9 ~L^Q<NrWNJ>&oX{~5>w^?!dbP#bVRV4ykRe|rEz1HBFjALi!}YuW!J2ObVzA0X3OcJuvzXyBXr|F7}8$o@ZOm@@z0K@Gd@@Bjb* v7fXX%D3a{Qvj2fkGpy@ubH8|F<_#(Ywt5h>Gj~2N(tnRDZ{7I{-A@G$8",
    "v1test": "c-qaAO%8-0425fE;gTbG6ug-n&7*jPSs53EXJZo(l^>m$%(vpFz<abMx@G{JLSQ2L$Y>_us|=-R0Zac$$I8#Edb8y>8lLRK#ZU99Fn-dMqavYt%So-zU@8yi*kx|Aq_F&A^mu=?8vla!g?E=jLTeNhiK?2LV@!r&Z${$^)1jQi64IUaP60i9X7RmWsanni g8^6gv&RtlMb-%",
    "val": "c-muNV5tB9{{RCP!1w )BmM9H9|VsdD8>AN0S{pO|NlP&d7%F94+d%j?gtDs2mEg#!N?EvIwWkEpF^x=|BoDaIDCx~2loH}6YFAj^ZkEl;G6pYuMgl=V2{Ox%>Q>#!*2Wg|Ns9!K$}?FL#YA(|NU*C(1>b0ar^)O_690?m-!!2asB@Q!+?S6?|5wo0C#gdcK",
    "test": "c-qC1K@Nl<3 J{PjJqCzImvi5J(@@12(xry{7Q)o7^KX?_!fjf(*ECHqBAY9%H_j=f9e4%mj*!RE<Dl|FJPep{X|b;fNw?+9O1)x^mDM0pXMe>d$aL4H4>pAlPaHwDUA?*abmyEo%tWT=laQOIt6c#tyZ#oD}mN1P)W9W0H(TNV<}N*13g3ymeNby?G9KHZlzhRYR+uM#Risy !R15ypz@",
}
ids = lambda k: sorted(bits(B[k].replace(" ", chr(96))))
O = "/tmp/c/out"
RARE = ["Gun", "Bullet"]
V1C = ["Gun", "Bullet", "Knife", "Wrench", "Pliers", "Scissors", "Hammer", "Sprayer", "Powerbank", "Lighter"]


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    i = np.prod(
        np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None), 2
    )
    A = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return i / np.maximum(A(a)[:, None] + A(b)[None] - i, 1e-9)


def match(P, G, c, t=0.5):
    q, n = [], 0
    for k, (p, g) in enumerate(zip(P, G)):
        gb = [b for b, l in zip(g["boxes"], g["labels"]) if l == c]
        n += len(gb)
        ix = sorted([j for j, l in enumerate(p["labels"]) if l == c], key=lambda j: -p["scores"][j])
        used = set()
        m = iou([p["boxes"][j] for j in ix], gb) if ix and gb else None
        for r, j in enumerate(ix):
            f = [(m[r, u], u) for u in range(len(gb)) if u not in used and m[r, u] >= t] if m is not None else []
            if f:
                used.add(max(f)[1])
            q.append((p["scores"][j], bool(f), k))
    q.sort(key=lambda v: -v[0])
    return np.array([v[0] for v in q]), np.array([v[1] for v in q], bool), n, np.array([v[2] for v in q], int)


def ap(P, G, c, t=0.5):
    _, tp, n, _ = match(P, G, c, t)
    if not len(tp):
        return 0.0
    u = np.cumsum(tp)
    a = u / n
    p = np.maximum.accumulate((u / np.arange(1, len(tp) + 1))[::-1])[::-1]
    return float(np.mean([p[i] if i < len(p) else 0.0 for i in np.searchsorted(a, np.linspace(0, 1, 101))]))


r4 = lambda v: round(float(v), 4)


# ------------------------------------------------ test bags at full resolution
def held():
    S = requests.get(PH + "samples.json", timeout=120).json()["samples"]
    S.sort(key=lambda s: s["filepath"].split("/")[-1])
    out = []
    d = f"{R}/pid"

    def get(a):
        i, sp = a
        o = f"{d}/raw{i:05d}.png"
        for k in range(8):
            if os.path.exists(o):
                break
            r = requests.get(PH + S[i]["filepath"], timeout=60)
            if r.status_code == 200:
                open(o, "wb").write(r.content)
            else:
                time.sleep(4 * (k + 1))
        w, _ = finish(cv2.imread(o), f"{d}/{i:05d}.jpg")
        ob = []
        for a in S[i]["detections"]["detections"]:
            x, y, bw, bh = a["bounding_box"]
            ob.append({"label": LB["pidray"][a["label"]], "box": inwin([x, y, x + bw, y + bh], w)})
        return {"path": f"{d}/{i:05d}.jpg", "source": "pidray", "split": sp, "objects": ob}

    with ThreadPoolExecutor(12) as ex:
        out += list(ex.map(get, [(i, s) for s in ("val", "test") for i in ids(s)]))
    srng = random.Random(0)
    for s, n in REM.items():
        t = time.time()
        coco = requests.get(HF + f"annotations/{n}_coco.json", timeout=300).json()
        an = defaultdict(list)
        [an[a["image_id"]].append(a) for a in coco["annotations"]]
        rows = []
        for i in choose(s, coco["images"], an, random.Random(0)):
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
            for r in srng.sample([r for r in rows if r["split"] == "train"], 600):
                r["split"] = "val"
        rows = [r for r in rows if r["split"] != "train"]
        assert zlib.crc32("|".join(sorted(r["name"] for r in rows)).encode()) == CRC[s], s
        z = f"/tmp/c/{n}.zip"
        os.system(f"wget -q -c -O {z} {HF}images_{n}.zip")
        with ProcessPoolExecutor(2) as ex:
            res = list(ex.map(job, [(z, [(r["file"], r["path"]) for r in rows[k::16]]) for k in range(16)]))
        for k, q in enumerate(res):
            for j, (w, _) in enumerate(q):
                for o in rows[k + 16 * j]["objects"]:
                    o["box"] = inwin(o["box"], w)
        out += rows
        os.remove(z)
        print(s, Counter(r["split"] for r in rows), round(time.time() - t), "s", flush=True)
    json.dump(out, open(f"{R}/held.json", "w"))
    print("HELD", Counter((r["source"], r["split"]) for r in out), flush=True)


# ------------------------------------------------ predict and score
def net(name):
    from ultralytics.nn.tasks import DetectionModel

    I = json.load(open(f"{O}/{name}/info.json"))
    m = DetectionModel(I["arch"] + ".yaml", nc=20, verbose=False)
    m.load_state_dict(
        {k: v.float() if v.dtype.is_floating_point else v for k, v in torch.load(f"{O}/{name}/{name}.pt").items()}
    )
    return m.eval().cuda(), I["size"]


def join(V):
    q = sorted(
        [
            (s, l, np.array(b, float), v)
            for v, p in enumerate(V)
            for b, s, l in zip(p["boxes"], p["scores"], p["labels"])
        ],
        key=lambda r: -r[0],
    )
    G = []
    for s, l, b, v in q:
        best, w = 0.55, None
        for g in G:
            if g["l"] == l and v not in g["v"]:
                i = iou([g["b"]], [b])[0, 0]
                if i >= best:
                    best, w = i, g
        if w is None:
            G.append(dict(l=l, b=b, m=b * s, v={v: s}))
        else:
            w["v"][v] = s
            w["m"] = w["m"] + b * s
            w["b"] = w["m"] / sum(w["v"].values())
    q = sorted([(sum(g["v"].values()) / len(V), g["l"], g["b"]) for g in G], key=lambda r: -r[0])
    return dict(boxes=[r[2].round(5).tolist() for r in q], scores=[float(r[0]) for r in q], labels=[r[1] for r in q])


class Pics(torch.utils.data.Dataset):
    def __init__(s, rows, z):
        s.r, s.z = rows, z

    def __len__(s):
        return len(s.r)

    def __getitem__(s, i):
        im = cv2.imread(s.r[i]["path"])
        h, w = im.shape[:2]
        r = min(s.z / h, s.z / w)
        nh, nw = round(h * r), round(w * r)
        t, l = (s.z - nh) // 2, (s.z - nw) // 2
        X = []
        for f in (None, 1, 0):
            v = im if f is None else np.ascontiguousarray(im[:, ::-1] if f == 1 else im[::-1])
            q = np.full((s.z, s.z, 3), 114, np.uint8)
            q[t : t + nh, l : l + nw] = cv2.resize(
                v, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
            )
            X.append(q[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(np.stack(X).copy()), torch.tensor(
            [l / r / w, t / r / h, r * w, r * h], dtype=torch.float64
        )


@torch.no_grad()
def predict(m, z, rows, looks=3):
    from torchvision.ops import batched_nms

    out = []
    for x, M in torch.utils.data.DataLoader(Pics(rows, z), 24, num_workers=2):
        V = []
        for f in range(looks):
            with torch.autocast("cuda", dtype=torch.float16):
                y = m(x[:, f].cuda().float() / 255)
            y = (y[0] if isinstance(y, (tuple, list)) else y).float()
            v = []
            for p, (a, b, W, H) in zip(y.transpose(1, 2), M.tolist()):
                q, c = torch.where(p[:, 4:] > 0.005)
                s = p[q, 4 + c]
                if len(s) > 1500:
                    k = s.topk(1500).indices
                    q, c, s = q[k], c[k], s[k]
                e = p[q, :4]
                e = torch.cat([e[:, :2] - e[:, 2:] / 2, e[:, :2] + e[:, 2:] / 2], 1)
                k = batched_nms(e, s, c, 0.6)[:100]
                e = (
                    (e[k] / torch.tensor([W, H, W, H], device=e.device) - torch.tensor([a, b, a, b], device=e.device))
                    .clamp(0, 1)
                    .cpu()
                    .double()
                    .numpy()
                )
                if f:
                    j = [0, 2] if f == 1 else [1, 3]
                    e[:, j] = 1 - e[:, j[::-1]]
                v.append(
                    dict(
                        boxes=e.round(5).tolist(),
                        scores=s[k].cpu().double().tolist(),
                        labels=[CL[i] for i in c[k].tolist()],
                    )
                )
            V.append(v)
        out += [join(list(v)) for v in zip(*V)] if looks > 1 else V[0]
    return out


def table(rows, P, only=CL, full=False):
    o = {}
    A = {}
    for s in SRC:
        k = [i for i, r in enumerate(rows) if r["source"] == s]
        p = [P[i] for i in k]
        g = [
            dict(boxes=[q["box"] for q in rows[i]["objects"]], labels=[q["label"] for q in rows[i]["objects"]])
            for i in k
        ]
        C = [c for c in CL if c in set(LB[s].values()) and c in only and sum(q["labels"].count(c) for q in g) >= 5]
        A[s] = {c: r4(ap(p, g, c)) for c in C}
        o[s] = r4(np.mean(list(A[s].values())))
        if full:
            o[s + "_95"] = r4(np.mean([ap(p, g, c, t) for c in C for t in np.arange(0.5, 1, 0.05)]))
    o["mean"] = r4(np.mean([o[s] for s in SRC]))
    if full:
        o["mean_95"] = r4(np.mean([o[s + "_95"] for s in SRC]))
        o["AP50"] = A
    return o


def score(name, deep=False):
    rows = json.load(open(f"{R}/held.json"))
    m, z = net(name)
    X = {}
    for sp in ("val", "test"):
        q = [r for r in rows if r["split"] == sp]
        X[sp] = table(q, predict(m, z, q, 1), full=deep)
        X[sp + "_v1classes"] = table(q, predict(m, z, q, 1), V1C)["mean"] if deep else None
        if deep:
            P = predict(m, z, q, 3)
            json.dump(P, open(f"{O}/{name}/pred_{sp}_flips.json", "w"))
            X[sp + "_3looks"] = table(q, P)
    json.dump(X, open(f"{O}/{name}/score.json", "w"))
    print("SCORE", name, json.dumps(X), flush=True)


# ------------------------------------------------ rare-class study: 50 real guns, 50 real bullets
def physics(T, rec, out, per=150):
    g = np.random.default_rng(0)
    cut = {c: [] for c in RARE}
    lab = lambda i: rec[i]["o"][0]["label"]
    for i in T:
        if lab(i) in RARE:
            im = cv2.imread(rec[i]["p"])
            h, w = im.shape[:2]
            q, m = cutout(im, np.array(rec[i]["o"][0]["poly"]) * [w, h])
            cut[lab(i)].append((nobg(q, m), m, max(m.shape) / max(h, w)))
    bg = [i for i in T if lab(i) not in RARE]
    for c in RARE:
        n = 0
        while n < per:
            r = rec[bg[g.integers(len(bg))]]
            q, m, rel = cut[c][g.integers(len(cut[c]))]
            a, f = g.uniform(0, 360), g.random() < 0.5
            th = g.uniform(0.75, 1.3)
            bag = cv2.imread(r["p"])
            H, W = bag.shape[:2]
            q, m = turn(q, m, a, rel * max(H, W) / max(m.shape) * g.uniform(0.75, 1.25), f)
            q = cv2.LUT(q, (255 * (np.arange(256) / 255) ** th).round().astype(np.uint8))
            h, w = m.shape
            if h >= H or w >= W or (m > 0).sum() < 40:
                continue
            ins = bagmask(bag)
            b = np.array(r["o"][0]["box"]) * [W, H, W, H]
            M = m > 0
            ok = False
            for _ in range(15):
                x, y = int(g.integers(0, W - w)), int(g.integers(0, H - h))
                if ins[y : y + h, x : x + w][M].mean() < 0.95:
                    continue
                t = bag[y : y + h, x : x + w][M].astype(np.float32).mean(1)
                if (t - t * q[M].astype(np.float32).mean(1) / 255).mean() < 20:
                    continue
                if max(0, min(x + w, b[2]) - max(x, b[0])) * max(0, min(y + h, b[3]) - max(y, b[1])) > 0.5 * min(
                    w * h, (b[2] - b[0]) * (b[3] - b[1])
                ):
                    continue
                ok = True
                break
            if not ok:
                continue
            bag[y : y + h, x : x + w] = cv2.multiply(bag[y : y + h, x : x + w], q, scale=1 / 255.0)
            ys, xs = np.where(M)
            save(
                out,
                f"physics_{c}_{n:04d}",
                bag,
                r["o"]
                + [
                    {
                        "label": c,
                        "box": [(x + xs.min()) / W, (y + ys.min()) / H, (x + xs.max() + 1) / W, (y + ys.max() + 1) / H],
                    }
                ],
            )
            n += 1


def save(d, name, img, ob):
    for k in ("images", "labels"):
        os.makedirs(f"{d}/{k}", exist_ok=True)
    f = f"{d}/images/{name}.png"
    if isinstance(img, str):
        if not os.path.lexists(f):
            os.symlink(img, f)
    else:
        cv2.imwrite(f, img)
    open(f"{d}/labels/{name}.txt", "w").write(
        "\n".join(
            f"{V1C.index(o['label'])} {(o['box'][0]+o['box'][2])/2:.6f} {(o['box'][1]+o['box'][3])/2:.6f} {o['box'][2]-o['box'][0]:.6f} {o['box'][3]-o['box'][1]:.6f}"
            for o in ob
            if o["label"] in V1C
        )
    )
    return f


def arms(names, seeds):
    from ultralytics import YOLO

    S = requests.get(PH + "samples.json", timeout=120).json()["samples"]
    S.sort(key=lambda s: s["filepath"].split("/")[-1])
    D = "/tmp/c/arms"
    X = dict(train=sorted(bits(V1)), val=ids("v1val"), test=ids("v1test"))
    rec = {}

    def get(i):
        o = f"{R}/pid/raw{i:05d}.png"
        for k in range(8):
            if os.path.exists(o):
                break
            r = requests.get(PH + S[i]["filepath"], timeout=60)
            if r.status_code == 200:
                open(o, "wb").write(r.content)
            else:
                time.sleep(4 * (k + 1))
        rec[i] = dict(
            p=o,
            o=[
                dict(
                    label=a["label"],
                    box=[
                        a["bounding_box"][0],
                        a["bounding_box"][1],
                        a["bounding_box"][0] + a["bounding_box"][2],
                        a["bounding_box"][1] + a["bounding_box"][3],
                    ],
                    poly=p["points"][0],
                )
                for a, p in zip(S[i]["detections"]["detections"], S[i]["polylines"]["polylines"])
            ],
        )

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(get, X["train"] + X["val"] + X["test"]))
    F = {s: [save(f"{D}/{s}", f"{i:05d}", rec[i]["p"], rec[i]["o"]) for i in q] for s, q in X.items()}
    if not os.path.exists(f"{D}/ok"):
        physics(X["train"], rec, f"{D}/physics")
        q = json.load(open(f"{O}/dif/syn/meta.json"))
        assert {m["bag"] for m in q} <= set(X["train"])
        for m in q:
            r = rec[m["bag"]]
            im, t = cv2.imread(r["p"]), cv2.imread(f"{O}/dif/syn/{m['file']}")
            H, W = im.shape[:2]
            im[m["y"] : m["y"] + t.shape[0], m["x"] : m["x"] + t.shape[1]] = t
            save(
                f"{D}/diffusion",
                m["file"][:-4],
                im,
                r["o"]
                + [{"label": m["label"], "box": [m["box"][0] / W, m["box"][1] / H, m["box"][2] / W, m["box"][3] / H]}],
            )
        open(f"{D}/ok", "w").write("1")
    syn = lambda k: sorted(glob.glob(f"{D}/{k}/images/*.png"))
    rare = lambda c: [f for f, i in zip(F["train"], X["train"]) if rec[i]["o"][0]["label"] == c]
    E = dict(
        real=[],
        oversample=[rare(c)[k % 50] for c in RARE for k in range(150)],
        physics=syn("physics"),
        diffusion=syn("diffusion"),
    )
    E["both"] = E["physics"] + E["diffusion"]
    print({k: len(v) for k, v in E.items()}, {k: len(v) for k, v in X.items()}, flush=True)
    G = {
        s: [
            dict(boxes=(np.array([o["box"] for o in rec[i]["o"]])).tolist(), labels=[o["label"] for o in rec[i]["o"]])
            for i in X[s]
        ]
        for s in ("val", "test")
    }
    for sd in seeds:
        for a in names:
            t = time.time()
            d = f"{D}/runs/{a}_{sd}"
            os.makedirs(d, exist_ok=True)
            if os.path.exists(d + "/score.json"):
                continue
            L = F["train"] + E[a]
            open(d + "/t.txt", "w").write("\n".join(L))
            json.dump(
                dict(path=D, train=d + "/t.txt", val=f"{D}/val/images", names=dict(enumerate(V1C))),
                open(d + "/data.yaml", "w"),
            )
            ep = max(1, round(1500 / math.ceil(len(L) / 16)))
            YOLO("yolo11n.pt").train(
                data=d + "/data.yaml",
                epochs=ep,
                imgsz=352,
                batch=16,
                project=D + "/runs",
                name=f"{a}_{sd}",
                exist_ok=True,
                seed=sd,
                device=0,
                workers=2,
                cache="ram",
                optimizer="AdamW",
                lr0=0.001,
                lrf=0.05,
                warmup_epochs=1,
                cos_lr=True,
                fliplr=0.5,
                flipud=0.5,
                degrees=15,
                scale=0.4,
                hsv_h=0.01,
                hsv_s=0.4,
                hsv_v=0.2,
                close_mosaic=max(1, ep // 5),
                val=False,
                plots=False,
                verbose=False,
            )
            m = YOLO(d + "/weights/last.pt")
            P = {}
            for s in ("val", "test"):
                P[s] = []
                for k in range(0, len(F[s]), 32):
                    for r in m.predict(
                        F[s][k : k + 32], imgsz=352, conf=0.001, iou=0.6, max_det=100, batch=32, verbose=False, device=0
                    ):
                        P[s].append(
                            dict(
                                boxes=r.boxes.xyxyn.tolist(),
                                scores=r.boxes.conf.tolist(),
                                labels=[V1C[int(c)] for c in r.boxes.cls],
                            )
                        )
            json.dump(
                judge(P, G) | dict(arm=a, seed=sd, steps=ep * math.ceil(len(L) / 16)), open(d + "/score.json", "w")
            )
            q = json.load(open(d + "/score.json"))
            q.pop("found")
            print("ARM", json.dumps(q), round((time.time() - t) / 60, 1), "min", flush=True)
    Q = [json.load(open(f)) for f in sorted(glob.glob(D + "/runs/*/score.json"))]
    H = {a: np.mean([q["found"] for q in Q if q["arm"] == a], 0) for a in {q["arm"] for q in Q}}
    g = np.random.default_rng(0)
    for x, y in (
        ("diffusion", "oversample"),
        ("diffusion", "physics"),
        ("both", "physics"),
        ("physics", "oversample"),
        ("both", "oversample"),
    ):
        if x in H and y in H:
            d = H[x] - H[y]
            print(
                "DIFF",
                x,
                "-",
                y,
                r4(d.mean()),
                np.quantile(d[g.integers(0, len(d), (2000, len(d)))].mean(1), [0.025, 0.975]).round(4).tolist(),
                flush=True,
            )


def judge(P, G):
    f = []
    for c in V1C:
        s, tp, _, _ = match(P["val"], G["val"], c)
        f += list(s[~tp]) if len(s) else []
    f = np.sort(f)[::-1]
    k = int(0.1 * len(G["val"]))
    th = float(np.nextafter(f[k], 1)) if len(f) > k else 0.0
    A = {c: ap(P["test"], G["test"], c) for c in V1C}
    rec = {}
    fd = []
    for c in RARE:
        s, tp, n, im = match(P["test"], G["test"], c)
        rec[c] = float(tp[s >= th].sum() / n)
        hit = set(im[tp & (s >= th)].tolist())
        fd += [float(i in hit) for i, g in enumerate(G["test"]) if c in g["labels"]]
    return dict(
        mAP50=r4(np.mean(list(A.values()))),
        rare_AP50=r4(np.mean([A[c] for c in RARE])),
        common_AP50=r4(np.mean([A[c] for c in V1C if c not in RARE])),
        rare_recall=r4(np.mean(list(rec.values()))),
        recall={c: r4(v) for c, v in rec.items()},
        threshold=th,
        found=fd,
    )


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "held":
        held()
    if a[1] == "score":
        score(a[2], len(a) > 3)
    if a[1] == "arms":
        arms(a[2].split(","), [int(x) for x in a[3].split(",")])

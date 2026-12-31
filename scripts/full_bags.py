"""Original, uncut pictures of 150 test bags per scanner. The live system must find the bag by itself, so it is tested on these."""
import io
import json
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, ".")
from xray_threat.loader import load_index  # noqa: E402
from xray_threat.multi_data import HF, REMOTE  # noqa: E402
from xray_threat.prepare import PIDRAY  # noqa: E402


def get(url, start=None, end=None):
    head = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for k in range(8):
        try:
            r = requests.get(url, headers=head, timeout=120)
            if r.status_code in (200, 206):
                return r
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"cannot read {url}")


class Remote(io.RawIOBase):
    """A file on a web server, read piece by piece. zipfile can then open one picture without the whole archive."""

    def __init__(self, url):
        self.url, self.at = url, 0
        self.size = int(get(url, 0, 0).headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, n, how=0):
        self.at = n if how == 0 else self.at + n if how == 1 else self.size + n
        return self.at

    def readinto(self, buf):
        n = min(len(buf), self.size - self.at)
        if n <= 0:
            return 0
        b = get(self.url, self.at, self.at + n - 1).content
        buf[:len(b)] = b
        self.at += len(b)
        return len(b)


def main(n=150, out=Path("data/full")):
    rows, rng, rep = load_index("data/v3/index.json", "test"), np.random.default_rng(0), []
    pidray = sorted(get(PIDRAY + "samples.json").json()["samples"], key=lambda s: Path(s["filepath"]).name)
    for s in sorted({*REMOTE, "pidray"}):
        (out / s).mkdir(parents=True, exist_ok=True)
        idx = [i for i, r in enumerate(rows) if r["source"] == s]
        pick = sorted(rng.permutation(idx)[:n].tolist())
        if s == "pidray":
            fetch = lambda r: get(PIDRAY + pidray[int(r["name"])]["filepath"]).content
        else:
            url = HF + f"images_{REMOTE[s]}.zip"
            info = {Path(i.filename).name: i for i in zipfile.ZipFile(io.BufferedReader(Remote(url), 1 << 20)).infolist()}

            def fetch(r, url=url, info=info):
                i = info[r["name"]]                                 # 30 fixed bytes, the name, an extra field, then the picture
                raw = get(url, i.header_offset, i.header_offset + 30 + 2000 + i.compress_size).content
                skip = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
                body = raw[skip:skip + i.compress_size]
                return body if i.compress_type == 0 else zlib.decompress(body, -15)

        def one(i):
            r = rows[i]
            f = out / s / (Path(r["path"]).stem + Path(r["name"]).suffix.lower().replace(".jpeg", ".jpg") if s != "pidray" else r["name"] + ".jpg")
            f.write_bytes(fetch(r))
            return {"row": r["path"], "file": str(f)}

        with ThreadPoolExecutor(12) as ex:
            rep += list(ex.map(one, pick))
        print(s, len(pick), flush=True)
    (out / "index.json").write_text(json.dumps(rep))


if __name__ == "__main__":
    main()

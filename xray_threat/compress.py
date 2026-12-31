"""Make the model small and fast: PyTorch -> ONNX -> INT8.

INT8 stores each weight in 8 bits instead of 32. To choose good ranges, we show the
model a few hundred training bags ("calibration"). The last layers (box decoding)
stay in float, because small errors there move the boxes.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from .loader import letterbox, load_index, read


def to_onnx(weights, out, imgsz):
    import torch

    from .infer import load_model

    model = load_model(weights).to("cpu").float()
    head = model.model[-1]
    head.export, head.format = True, "onnx"
    x = torch.zeros(1, 3, imgsz, imgsz)
    torch.onnx.export(model, x, str(out), input_names=["images"], output_names=["output"], opset_version=17, dynamo=False)
    import onnx
    import onnxslim
    onnx.save(onnxslim.slim(onnx.load(str(out))), str(out))


def picture(row, size):
    sq, *_ = letterbox(read(row), size)
    return np.ascontiguousarray(sq[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255


def to_int8(src, out, size, rows):
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"images": picture(r, size)} for r in rows])

        def get_next(self):
            return next(self.it, None)

    pre = Path(out).with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    g = onnx.load(str(pre)).graph
    # Everything after the last convolutions is box arithmetic: keep it in float.
    conv = [n.name for n in g.node if n.op_type == "Conv"]
    skip = [n.name for n in g.node if n.op_type not in ("Conv", "MatMul", "Add", "Concat", "MaxPool", "Resize", "Mul", "Sigmoid", "Split")]
    order = {n.name: i for i, n in enumerate(g.node)}
    skip += [n.name for n in g.node if order[n.name] > max(order[c] for c in conv)]
    skip += [n.name for n in g.node if "/model.23/" in n.name and n.op_type != "Conv"]
    skip += [n.name for n in g.node if n.op_type == "Conv" and ("dfl" in n.name or "cv2" in n.name and "model.23" in n.name and n.name.endswith("2/Conv"))]
    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
                    activation_type=QuantType.QUInt8, calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=sorted(set(skip)),
                    op_types_to_quantize=["Conv", "MatMul", "Concat", "MaxPool", "Resize"])
    pre.unlink()


class Onnx:
    """Runs an ONNX detector on index rows, same steps as infer.predict."""

    def __init__(self, path, size, threads=0):
        import onnxruntime as ort

        o = ort.SessionOptions()
        if threads:
            o.intra_op_num_threads = threads
        self.s, self.size = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"]), size
        self.name = self.s.get_inputs()[0].name

    def __call__(self, rows, conf=0.005):
        import torch

        from .infer import decode

        out = []
        for r in rows:
            img = read(r)
            sq, k, left, top = letterbox(img, self.size)
            x = np.ascontiguousarray(sq[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255
            y = torch.from_numpy(self.s.run(None, {self.name: x})[0])
            out += decode(y, [(k, left, top, img.shape[1], img.shape[0])], conf)
        return out


def speed(path, size, threads, n=60):
    m = Onnx(path, size, threads)
    x = np.random.rand(1, 3, size, size).astype(np.float32)
    for _ in range(8):
        m.s.run(None, {m.name: x})
    t = []
    for _ in range(n):
        a = time.perf_counter()
        m.s.run(None, {m.name: x})
        t.append((time.perf_counter() - a) * 1000)
    return round(float(np.median(t)), 1)


def main():
    from .evaluate_multi import score
    from .infer import size_of

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--imgsz", type=int, help="default: the size it learned with")
    ap.add_argument("--name", default="detector_v3")
    ap.add_argument("--n", type=int, default=150, help="test bags per scanner")
    ap.add_argument("--out", default="results/compress.json")
    a = ap.parse_args()
    a.imgsz = size_of(a.run, a.imgsz)
    fp, q8 = Path(f"models/{a.name}.onnx"), Path(f"models/{a.name}_int8.onnx")
    to_onnx(Path(a.run) / "last.pt", fp, a.imgsz)
    rng = np.random.default_rng(0)
    train, test = load_index(split="train"), load_index(split="test")
    by = lambda rows, n: [rows[i] for s in sorted({r["source"] for r in rows}) for i in
                          rng.permutation([k for k, r in enumerate(rows) if r["source"] == s])[:n]]
    to_int8(fp, q8, a.imgsz, by(train, 50))
    pick = by(test, a.n)
    rep = {"imgsz": a.imgsz, "bags": len(pick), "cores": os.cpu_count()}
    for name, f in (("float32", fp), ("int8", q8)):
        rep[name] = {"megabytes": round(f.stat().st_size / 1e6, 1), "ms_model_only": speed(f, a.imgsz, 0),
                     "mAP50": score(pick, Onnx(f, a.imgsz)(pick), full=False)["mean_over_scanners_mAP50"]}
        print(name, rep[name], flush=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

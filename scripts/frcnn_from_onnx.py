"""Get COCO weights for torchvision Faster R-CNN (MobileNetV3, 320) from the ONNX Model Zoo.

Only needed when download.pytorch.org is blocked. Convolutions keep their names in
the ONNX file. Frozen batch norm was folded into one Mul and one Add, so we read
those two constants and write them back as an equal batch norm.
"""
import sys

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn


def convert(path: str) -> dict:
    g = onnx.load(path).graph
    const = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    users = {}
    for n in g.node:
        if n.op_type == "Constant":
            const[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
        for i in n.input:
            users.setdefault(i, []).append(n)
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None)
    sd = model.state_dict()
    done = set()
    for k in sd:
        if k in const and const[k].shape == tuple(sd[k].shape):
            sd[k] = torch.tensor(const[k])
            done.add(k)

    def step(name, op):
        for n in users.get(name, []):
            if n.op_type == op:
                c = [i for i in n.input if i in const]
                if c:
                    return n.output[0], torch.tensor(np.array(const[c[0]])).flatten().float()
        return None, None

    for n in g.node:
        if n.op_type != "Conv" or n.input[1] not in sd:
            continue
        bn = n.input[1][: -len("0.weight")] + "1."
        if bn + "running_var" not in sd:
            continue
        out, scale = step(n.output[0], "Mul")
        _, bias = step(out, "Add")
        sd[bn + "weight"], sd[bn + "bias"] = scale, bias
        sd[bn + "running_mean"] = torch.zeros_like(bias)
        sd[bn + "running_var"] = torch.full_like(scale, 1 - model.backbone.body["0"][1].eps)
        done |= {bn + x for x in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")}
    missing = [k for k in sd if k not in done]
    if missing:
        raise RuntimeError(f"not found in the ONNX file: {missing[:5]}")
    return sd


if __name__ == "__main__":
    torch.save(convert(sys.argv[1]), sys.argv[2])
    print("saved", sys.argv[2])

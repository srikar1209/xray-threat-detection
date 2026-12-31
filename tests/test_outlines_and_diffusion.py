import json
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from xray_threat.rare_items import item_diffusion as dif  # noqa: E402
from xray_threat import segment as seg  # noqa: E402


def gun(angle):
    """An L shape on white, turned."""
    img, mask = np.full((200, 200, 3), 255, np.uint8), np.zeros((200, 200), np.uint8)
    cv2.rectangle(mask, (50, 90), (150, 110), 255, -1)
    cv2.rectangle(mask, (130, 90), (150, 140), 255, -1)
    mask = cv2.warpAffine(mask, cv2.getRotationMatrix2D((100, 100), angle, 1), (200, 200), flags=cv2.INTER_NEAREST)
    img[mask > 0] = (90, 60, 30)
    return img, mask


@pytest.mark.parametrize("angle", [0, 37, 90, 141])
def test_lay_flat_makes_the_long_side_horizontal(angle):
    x = dif.lay_flat(*gun(angle))
    assert x.shape == (dif.H, dif.W, 4)
    ys, xs = np.where(x[..., 3] > 127)
    assert np.ptp(xs) > 1.5 * np.ptp(ys) and np.ptp(xs) > 0.8 * dif.W


def test_noise_mix_keeps_the_energy():
    a, s = dif.mix(torch.linspace(0, 1, 11))
    assert torch.allclose(a ** 2 + s ** 2, torch.ones_like(a), atol=1e-5)


def test_v_prediction_can_be_undone():
    """If the network were perfect, one step would give back the exact picture."""
    x, eps, t = torch.rand(2, 4, 8, 8), torch.randn(2, 4, 8, 8), torch.tensor([0.3, 0.8])
    a, s = dif.mix(t)
    noisy, v = a * x + s * eps, a * eps - s * x
    assert torch.allclose(a * noisy - s * v, x, atol=1e-5)


def test_code_and_picture_shapes():
    ae, net = dif.Autoencoder(ch=(16, 24, 32)), dif.Denoiser(d=32, layers=2, heads=4)
    z = ae.encode(torch.zeros(2, 4, dif.H, dif.W))
    assert z.shape == (2, dif.CODE, dif.CH, dif.CW) and ae.decode(z).shape == (2, 4, dif.H, dif.W)
    assert net(z, torch.tensor([0.5, 0.5]), torch.tensor([0, 1])).shape == z.shape


def test_clean_rejects_empty_and_broken_items():
    empty = torch.full((4, dif.H, dif.W), 1.0)
    empty[3] = -1
    assert dif.clean(empty) is None
    good = torch.from_numpy(dif.lay_flat(*gun(20)).astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
    patch, mask = dif.clean(good)
    assert patch.shape[:2] == mask.shape and (patch[mask == 0] == 255).all()


def test_unet_shape_and_window():
    assert seg.UNet()(torch.zeros(2, 3, seg.SIZE, seg.SIZE)).shape == (2, seg.SIZE, seg.SIZE)
    a, b, c, d = seg.window([0.0, 0.0, 0.5, 1.0], 100, 80)
    assert a == 0 and b == 0 and 50 < c <= 100 and d == 80


@pytest.mark.skipif(not Path("models/inspector.json").exists(), reason="no trained model")
def test_live_system_finds_items_in_the_examples():
    from xray_threat.inspector import Inspector

    m, truth = Inspector(threads=1), json.loads(Path("ui/web/examples/examples.json").read_text())
    for e in truth[:5]:                                 # the first five show one threat each
        r = m(cv2.imread(f"ui/web/examples/{e['file']}"))
        assert r["decision"] == "alarm" and any(d["label"].lower() in e["truth"] for d in r["detections"])
        best = max((d for d in r["detections"] if d["threat"]), key=lambda d: d["probability"])
        x1, y1, x2, y2 = best["box"]
        o = np.array(best["outline"])
        assert len(o) >= 3 and (o[:, 0] >= x1 - 0.2 * (x2 - x1) - 4).all() and (o[:, 1] <= y2 + 0.2 * (y2 - y1) + 4).all()

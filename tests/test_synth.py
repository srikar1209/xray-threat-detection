import cv2
import numpy as np

from xray_threat.rare_items.make_synthetic import blend, quality
from xray_threat.synth import cut_out, thickness, transform


def test_physics_blend_is_beer_lambert():
    """Two layers with 50% and 40% transmission must give 20%."""
    bag = np.full((20, 20, 3), 128, np.uint8)
    patch = np.full((10, 10, 3), 102, np.uint8)
    mask = np.full((10, 10), 255, np.uint8)
    out = blend(bag, patch, mask, 5, 5, "physics")
    assert abs(int(out[10, 10, 0]) - 0.5 * 0.4 * 255) <= 1
    assert out[0, 0, 0] == 128                     # nothing changes outside


def test_physics_blend_never_gets_lighter_but_naive_does():
    rng = np.random.default_rng(0)
    bag = rng.integers(0, 100, (30, 30, 3), np.uint8)      # dark bag
    patch = np.full((10, 10, 3), 200, np.uint8)            # light item
    mask = np.full((10, 10), 255, np.uint8)
    assert (blend(bag, patch, mask, 3, 3, "physics") <= bag).all()
    assert (blend(bag, patch, mask, 3, 3, "naive") > bag).any()


def test_thickness_uses_power_law():
    p = np.full((2, 2, 3), 128, np.uint8)
    assert abs(int(thickness(p, 2.0)[0, 0, 0]) - 255 * (128 / 255) ** 2) <= 1


def test_rotation_keeps_the_whole_item():
    img = np.full((200, 200, 3), 255, np.uint8)
    cv2.rectangle(img, (40, 80), (160, 110), (0, 0, 0), -1)
    patch, mask = cut_out(img, [[40, 80], [160, 80], [160, 110], [40, 110]])
    area = (mask > 0).sum()
    for angle in (0, 37, 90, 211):
        _, m = transform(patch, mask, angle, 1.0, False)
        assert abs((m > 0).sum() - area) / area < 0.05    # one pixel row of rounding is fine


def test_quality_rejects_outside_bag():
    bag = np.full((50, 50, 3), 200, np.uint8)
    patch, mask = np.zeros((10, 10, 3), np.uint8), np.full((10, 10), 255, np.uint8)
    inside = np.zeros((50, 50), np.uint8)
    inside[20:, 20:] = 1
    assert quality(bag, patch, mask, 0, 0, inside, None) == "outside_bag"
    assert quality(bag, patch, mask, 25, 25, inside, None) is None

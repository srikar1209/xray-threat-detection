import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from xray_threat.rare_items.train_other import freeze_batch_norm


def test_frozen_batch_norm_gives_the_same_output_in_train_mode():
    """The bug this guards against: train mode used batch statistics, not the loaded ones."""
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    with torch.no_grad():
        net[1].running_mean += 0.7
        net[1].running_var *= 2
    x = torch.randn(2, 3, 16, 16)
    want = net.eval()(x)
    freeze_batch_norm(net)
    assert torch.allclose(net.train()(x), want, atol=1e-5)
    assert not list(net[1].parameters())

import pytest
import torch

from fakescope.models import (
    MODEL_NAMES,
    DualStreamNet,
    LogSpectrum,
    build_model,
    load_checkpoint,
    save_checkpoint,
)


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("size", [32, 96])
def test_one_logit_per_image(name, size):
    model = build_model(name, image_size=size).eval()
    with torch.no_grad():
        out = model(torch.randn(3, 3, size, size))
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("vgg")


def test_gate_is_between_0_and_1():
    model = DualStreamNet().eval()
    with torch.no_grad():
        model(torch.randn(2, 3, 32, 32))
    g = model.last_gate
    assert g.shape == (2, 128) and (g >= 0).all() and (g <= 1).all()


def test_spectrum_sees_a_checkerboard_at_the_highest_frequency():
    checker = (torch.arange(32)[:, None] + torch.arange(32)[None, :]) % 2
    x = checker.float().expand(1, 3, 32, 32)
    spec = LogSpectrum()(x)[0, 0]
    # After fftshift the Nyquist frequency (period 2 pixels in both directions) sits at the corner.
    assert spec[0, 0] == spec.max()
    assert spec.shape == (32, 32)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_checkpoint_round_trip(tmp_path, name):
    model = build_model(name, 32).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model(x)
    save_checkpoint(tmp_path / "m.pt", model, name, 32, epoch=3)
    loaded, meta = load_checkpoint(tmp_path / "m.pt")
    with torch.no_grad():
        assert torch.allclose(loaded(x), expected, atol=1e-6)
    assert meta["model"] == name and meta["epoch"] == 3 and "state_dict" not in meta

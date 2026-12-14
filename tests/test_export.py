import numpy as np
import pytest
import torch

from fakescope.export import BrowserModel, MatrixLogSpectrum, export_onnx
from fakescope.gradcam import GradCAM
from fakescope.models import LogSpectrum, build_model, save_checkpoint


def _randomise_bn(model):
    # Fresh BatchNorm layers are identity-like; give them real statistics so the check means something.
    torch.manual_seed(1)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.2, 0.2)
            m.running_var.uniform_(0.5, 1.5)
    return model.eval()


def test_matrix_spectrum_matches_fft():
    x = torch.randn(2, 3, 32, 32)
    assert torch.allclose(MatrixLogSpectrum(32)(x), LogSpectrum()(x), atol=1e-4)


@pytest.mark.parametrize("name", ["cnn", "resnet18", "dualstream"])
def test_browser_model_matches_pytorch_and_gradcam(name):
    torch.manual_seed(0)
    model = _randomise_bn(build_model(name, 32))
    x = torch.randn(1, 3, 32, 32)
    prob, cam_fake, cam_real, gate = BrowserModel(model, 32)(x)

    with GradCAM(model) as cam:
        ref_fake, ref_prob = cam(x, "fake")
        ref_real, _ = cam(x, "real")
    assert torch.allclose(prob, ref_prob, atol=1e-5)
    assert torch.allclose(cam_fake, ref_fake, atol=1e-3)
    assert torch.allclose(cam_real, ref_real, atol=1e-3)
    if name == "dualstream":
        model(x)
        assert gate.item() == pytest.approx(model.last_gate.mean().item(), abs=1e-5)
    else:
        assert gate.item() == -1


def test_onnx_export_runs(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    torch.manual_seed(0)
    model = _randomise_bn(build_model("dualstream", 32))
    ckpt = tmp_path / "m.pt"
    save_checkpoint(ckpt, model, "dualstream", 32, epoch=1, val_metrics={"roc_auc": 0.5})
    info = export_onnx(ckpt, tmp_path / "model.onnx")
    assert info["model"] == "dualstream" and (tmp_path / "model.json").exists()

    x = torch.randn(1, 3, 32, 32)
    session = ort.InferenceSession(str(tmp_path / "model.onnx"))
    got = session.run(None, {"image": x.numpy()})
    want = [t.detach().numpy() for t in BrowserModel(model, 32)(x)]
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, atol=1e-4)

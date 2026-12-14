"""Export a checkpoint to ONNX for the in-browser demo (``fakescope-export``).

The browser has no autograd, so the exported graph computes Grad-CAM itself. Every model here ends
with "global average pool -> small head", which makes the Grad-CAM weights (the gradient of the
logit with respect to the pooled features, averaged over positions) cheap to write out in closed
form. ``BrowserModel`` returns, for one 32x32-ish normalised image:

* ``prob_fake``  P(fake), shape (1,)
* ``cam_fake``   Grad-CAM heatmap for FAKE, (1, H, W) in [0, 1]
* ``cam_real``   Grad-CAM heatmap for REAL, (1, H, W) in [0, 1]
* ``gate``       mean dual-stream gate (share of the decision taken from the pixels); -1 otherwise

``tests/test_export.py`` checks all four against the PyTorch model and ``fakescope.gradcam``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IMAGENET_MEAN, IMAGENET_STD
from .models import DualStreamNet, ResNetDetector, SimpleCNN, load_checkpoint


def _dft_matrices(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Real and imaginary parts of the orthonormal DFT matrix with fftshift folded in (rows)."""
    k = torch.arange(n, dtype=torch.float64)
    angle = -2 * math.pi * torch.outer(k, k) / n
    real, imag = torch.cos(angle) / math.sqrt(n), torch.sin(angle) / math.sqrt(n)
    shift = torch.roll(torch.arange(n), n // 2)  # fftshift: output row i comes from row shift[i]
    return real[shift].float(), imag[shift].float()


class MatrixLogSpectrum(nn.Module):
    """Same output as ``models.LogSpectrum``, but the FFT is two matrix products (exports to ONNX)."""

    def __init__(self, n: int):
        super().__init__()
        real, imag = _dft_matrices(n)
        self.register_buffer("left_r", real)
        self.register_buffer("left_i", imag)
        self.register_buffer("right_r", real.t().contiguous())
        self.register_buffer("right_i", imag.t().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
        ar, ai = self.left_r @ grey, self.left_i @ grey  # (L X), real input
        yr = ar @ self.right_r - ai @ self.right_i
        yi = ar @ self.right_i + ai @ self.right_r
        mag = torch.log1p(torch.sqrt(yr * yr + yi * yi))
        n = mag.shape[-1] * mag.shape[-2]
        mean = mag.mean(dim=(-2, -1), keepdim=True)
        std = torch.sqrt(((mag - mean) ** 2).sum(dim=(-2, -1), keepdim=True) / (n - 1))
        return (mag - mean) / (std + 1e-6)


def _cam(acts: torch.Tensor, weights: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """ReLU(sum_c w_c A_c), upsampled to the input size and scaled to [0, 1] (as in GradCAM)."""
    cam = F.relu((weights[:, :, None, None] * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False).squeeze(1)
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    return cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)


class BrowserModel(nn.Module):
    def __init__(self, model: nn.Module, image_size: int):
        super().__init__()
        if not isinstance(model, (DualStreamNet, SimpleCNN, ResNetDetector)):
            raise TypeError(f"cannot export {type(model).__name__}")
        self.model = model.eval()
        self.size = (image_size, image_size)
        if isinstance(model, DualStreamNet):
            self.spectrum = MatrixLogSpectrum(image_size)

    def _features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(activations at the Grad-CAM layer, logit, d logit / d pooled features, gate)."""
        m = self.model
        if isinstance(m, SimpleCNN):
            acts = m.encoder.features(x)
            linear = m.head[-1]
            logit = linear(acts.mean(dim=(2, 3)))[:, 0]
            return acts, logit, linear.weight.expand(x.shape[0], -1), -torch.ones_like(logit)
        if isinstance(m, ResNetDetector):
            net = m.net
            h = net.maxpool(net.relu(net.bn1(net.conv1(x))))
            acts = net.layer4(net.layer3(net.layer2(net.layer1(h))))
            logit = net.fc(acts.mean(dim=(2, 3)))[:, 0]
            return acts, logit, net.fc.weight.expand(x.shape[0], -1), -torch.ones_like(logit)

        # Dual-stream: logit = w . relu(u) + b, u = g*s + (1-g)*f, g = sigmoid(Wg [s; f] + bg),
        # s = Ws p + bs, with p the pooled spatial activations. Back-propagate by hand to p.
        acts = m.spatial.features(x)
        pooled = acts.mean(dim=(2, 3))
        s = m.proj_spatial(pooled)
        f = m.proj_frequency(m.frequency(self.spectrum(x)))
        g = m.gate(torch.cat([s, f], dim=1))
        u = g * s + (1 - g) * f
        head = m.head[-1]
        logit = head(F.relu(u))[:, 0]
        d_u = head.weight * (u > 0).float()
        d_z = d_u * (s - f) * g * (1 - g)
        dim = s.shape[1]
        d_s = d_u * g + d_z @ m.gate[0].weight[:, :dim]
        d_pooled = d_s @ m.proj_spatial.weight
        return acts, logit, d_pooled, g.mean(dim=1)

    def forward(self, x: torch.Tensor):
        acts, logit, grad, gate = self._features(x)
        return torch.sigmoid(logit), _cam(acts, grad, self.size), _cam(acts, -grad, self.size), gate


def export_onnx(checkpoint: str | Path, out: str | Path) -> dict:
    """Write ``out`` (.onnx) and a matching ``.json`` with what the browser needs to preprocess."""
    model, meta = load_checkpoint(checkpoint, "cpu")
    size = meta["image_size"]
    wrapper = BrowserModel(model, size).eval()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out),
        input_names=["image"],
        output_names=["prob_fake", "cam_fake", "cam_real", "gate"],
        opset_version=17,
        dynamo=False,
    )
    info = {
        "model": meta["model"],
        "image_size": size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "epoch": meta.get("epoch"),
        "augment": (meta.get("config") or {}).get("augment", "none"),
        "val_roc_auc": (meta.get("val_metrics") or {}).get("roc_auc"),
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export a checkpoint to ONNX for the browser demo.")
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default="site/model.onnx")
    a = ap.parse_args(argv)
    info = export_onnx(a.checkpoint, a.out)
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB): {info}")


if __name__ == "__main__":
    main()

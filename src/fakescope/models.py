"""Detector models. Every model maps a batch of normalised RGB images to one logit per image
(positive = fake) and exposes ``cam_layer``, the convolutional layer used for Grad-CAM.

* ``cnn``        a small six-layer CNN baseline.
* ``resnet18``   ResNet-18 (optionally ImageNet-pretrained); the stem is adapted for small images.
* ``dualstream`` the proposed model: a spatial CNN on the pixels and a CNN on the image's Fourier
                 spectrum, fused by a learned gate. Image generators upsample their output, which
                 leaves periodic traces that are easier to see in the spectrum than in the pixels;
                 the gate shows how much each decision relied on each view.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

MODEL_NAMES = ("cnn", "resnet18", "dualstream")


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ConvEncoder(nn.Module):
    """Conv blocks with 2x max-pooling between them, then adaptive average pooling and flatten.

    ``pool_size=1`` gives a position-free feature vector (right for pixels). A larger pool keeps
    a coarse map of *where* the energy is, which matters for a spectrum: a peak at the highest
    frequencies means something different from one at the centre.
    """

    def __init__(self, in_channels: int, widths: tuple[int, ...], pool_size: int = 1):
        super().__init__()
        layers: list[nn.Module] = []
        c = in_channels
        for i, w in enumerate(widths):
            layers.append(conv_block(c, w))
            c = w
            if i < len(widths) - 1:
                layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.pool_size = pool_size
        self.out_dim = c * pool_size * pool_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(self.features(x), self.pool_size).flatten(1)


class SimpleCNN(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.encoder = ConvEncoder(3, (32, 64, 128))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.encoder.out_dim, 1))
        self.cam_layer = self.encoder.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).squeeze(1)


class ResNetDetector(nn.Module):
    def __init__(self, image_size: int = 32, pretrained: bool = False):
        super().__init__()
        net = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT if pretrained else None)
        if image_size <= 64:
            # The ImageNet stem shrinks the input 4x before the first block; on 32 px images that
            # throws away exactly the fine detail we need. Use a 3x3 stride-1 stem instead.
            net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
            net.maxpool = nn.Identity()
        net.fc = nn.Linear(net.fc.in_features, 1)
        self.net = net
        self.cam_layer = net.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class LogSpectrum(nn.Module):
    """Centred log-magnitude 2-D Fourier spectrum of the grey-scale image, standardised per image."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1).float()
        spectrum = torch.fft.fftshift(torch.fft.fft2(grey, norm="ortho"), dim=(-2, -1))
        mag = torch.log1p(spectrum.abs())
        mean = mag.mean(dim=(-2, -1), keepdim=True)
        std = mag.std(dim=(-2, -1), keepdim=True)
        return (mag - mean) / (std + 1e-6)


class DualStreamNet(nn.Module):
    """Spatial branch + frequency branch, fused per feature by a learned sigmoid gate.

    fused = g * spatial + (1 - g) * frequency, with g = sigmoid(W [spatial; frequency] + b).
    ``last_gate`` holds g from the latest forward pass: values near 1 mean the decision leaned on
    the pixels, near 0 on the spectrum.
    """

    def __init__(self, dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.spatial = ConvEncoder(3, (32, 64, 128), pool_size=1)
        self.spectrum = LogSpectrum()
        self.frequency = ConvEncoder(1, (16, 32, 64), pool_size=4)
        self.proj_spatial = nn.Linear(self.spatial.out_dim, dim)
        self.proj_frequency = nn.Linear(self.frequency.out_dim, dim)
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.Sigmoid())
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, 1))
        self.cam_layer = self.spatial.features[-1]
        self.last_gate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.proj_spatial(self.spatial(x))
        f = self.proj_frequency(self.frequency(self.spectrum(x)))
        g = self.gate(torch.cat([s, f], dim=1))
        self.last_gate = g.detach()
        return self.head(g * s + (1 - g) * f).squeeze(1)


def build_model(name: str, image_size: int = 32, pretrained: bool = False) -> nn.Module:
    if name == "cnn":
        return SimpleCNN()
    if name == "resnet18":
        return ResNetDetector(image_size, pretrained)
    if name == "dualstream":
        return DualStreamNet()
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: nn.Module, name: str, image_size: int, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": name, "image_size": image_size, "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild a model from a checkpoint; returns (model in eval mode, metadata)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["model"], ckpt["image_size"])
    model.load_state_dict(ckpt.pop("state_dict"))
    return model.to(device).eval(), ckpt

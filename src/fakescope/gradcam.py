"""Grad-CAM: which regions pushed the model towards its answer."""

from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Grad-CAM on ``layer`` (default: the model's ``cam_layer``).

    ``target="fake"`` highlights evidence for FAKE, ``"real"`` evidence for REAL.
    Use as a context manager, or call ``remove()`` when done, to drop the hook.
    """

    def __init__(self, model: nn.Module, layer: nn.Module | None = None):
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handle = (layer or model.cam_layer).register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output: torch.Tensor) -> None:
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def __call__(self, x: torch.Tensor, target: str = "fake") -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (heatmaps scaled to [0, 1] with shape (B, H, W), fake probabilities (B,))."""
        if target not in ("fake", "real"):
            raise ValueError("target must be 'fake' or 'real'")
        self.model.eval()
        with torch.enable_grad():
            logits = self.model(x)
            score = logits if target == "fake" else -logits
            self.model.zero_grad(set_to_none=True)
            score.sum().backward()
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.detach(), torch.sigmoid(logits).detach()

    def remove(self) -> None:
        self._handle.remove()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, *exc) -> None:
        self.remove()


def overlay(image: Image.Image, cam: np.ndarray | torch.Tensor, alpha: float = 0.45) -> Image.Image:
    """Blend a [0, 1] heatmap (any size) over an RGB image, using the 'jet' colour map."""
    if isinstance(cam, torch.Tensor):
        cam = cam.cpu().numpy()
    image = image.convert("RGB")
    heat = Image.fromarray(np.uint8(np.clip(cam, 0, 1) * 255)).resize(image.size, Image.BILINEAR)
    coloured = matplotlib.colormaps["jet"](np.asarray(heat) / 255.0)[..., :3]
    blended = (1 - alpha) * np.asarray(image, dtype=float) / 255.0 + alpha * coloured
    return Image.fromarray(np.uint8(np.clip(blended, 0, 1) * 255))

"""Score single images (``fakescope-predict``)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from .data import build_transform
from .gradcam import GradCAM, overlay
from .models import DualStreamNet, load_checkpoint


def predict_image(
    model: torch.nn.Module,
    meta: dict,
    image: Image.Image | str | Path,
    device: torch.device | str = "cpu",
    heatmap: bool = False,
    display_size: int = 384,
) -> dict:
    """Score one image.

    Returns ``label``, ``fake_probability``, ``spatial_weight`` (dual-stream model only: the mean
    gate value, i.e. the share of the decision taken from the pixels rather than the spectrum) and,
    with ``heatmap=True``, a Grad-CAM overlay of the evidence for the predicted label.
    """
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")
    x = build_transform(meta["image_size"])(image).unsqueeze(0).to(device)

    if heatmap:
        with GradCAM(model) as cam:
            fake_map, prob = cam(x, "fake")
            if prob.item() < 0.5:
                real_map, _ = cam(x, "real")
        p = prob.item()
        chosen = fake_map if p >= 0.5 else real_map
    else:
        with torch.no_grad():
            p = torch.sigmoid(model.eval()(x)).item()

    result = {"label": "FAKE" if p >= 0.5 else "REAL", "fake_probability": p}
    if isinstance(model, DualStreamNet) and model.last_gate is not None:
        result["spatial_weight"] = float(model.last_gate.mean())
    if heatmap:
        scale = display_size / max(image.size)
        shown = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.NEAREST if scale > 2 else Image.BICUBIC,
        )
        result["heatmap"] = overlay(shown, chosen[0])
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Say whether images are real or AI-generated.")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--heatmap-dir", default=None, help="also save Grad-CAM overlays here")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(args.checkpoint, device)
    out = Path(args.heatmap_dir) if args.heatmap_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        r = predict_image(model, meta, path, device, heatmap=out is not None)
        extra = f"  pixels/spectrum {r['spatial_weight']:.2f}" if "spatial_weight" in r else ""
        print(f"{r['label']:4}  P(fake) {r['fake_probability']:.3f}{extra}  {path}")
        if out:
            r["heatmap"].save(out / f"{Path(path).stem}_gradcam.png")


if __name__ == "__main__":
    main()

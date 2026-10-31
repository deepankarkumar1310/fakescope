"""How detectors hold up when images are compressed, blurred, resized or noisy (``fakescope-robustness``).

Images shared online are rarely pristine: platforms re-compress and resize them. A detector that
only works on untouched files is of little use, so each model is re-scored after every change.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from .data import find_split_dirs, load_split  # noqa: E402
from .evaluate import compute_metrics, markdown_table, predict_probs  # noqa: E402
from .models import load_checkpoint  # noqa: E402


class JPEG:
    def __init__(self, quality: int):
        self.quality = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=self.quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class Blur:
    def __init__(self, radius: float):
        self.radius = radius

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.filter(ImageFilter.GaussianBlur(self.radius))


class Rescale:
    """Shrink by ``factor`` then enlarge back, as a resize-on-upload would."""

    def __init__(self, factor: float):
        self.factor = factor

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        small = img.resize((max(1, round(w * self.factor)), max(1, round(h * self.factor))), Image.BICUBIC)
        return small.resize((w, h), Image.BICUBIC)


class Noise:
    """Additive Gaussian noise, ``sigma`` on the 0-255 scale."""

    def __init__(self, sigma: float, seed: int = 0):
        self.sigma = sigma
        self.seed = seed

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        rng = np.random.default_rng(self.seed + int(arr.sum()) % 100_000)
        noisy = arr + rng.normal(0, self.sigma, arr.shape)
        return Image.fromarray(np.uint8(np.clip(noisy, 0, 255)))


PERTURBATIONS = {
    "clean": None,
    "jpeg_q90": JPEG(90),
    "jpeg_q75": JPEG(75),
    "jpeg_q50": JPEG(50),
    "blur_r0.5": Blur(0.5),
    "blur_r1": Blur(1.0),
    "rescale_0.5": Rescale(0.5),
    "noise_s5": Noise(5),
}


def evaluate_robustness(
    checkpoint: str,
    data_dir: str,
    split: str = "test",
    eval_limit: int | None = None,
    batch_size: int = 256,
    num_workers: int = 2,
) -> dict[str, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(checkpoint, device)
    folder = find_split_dirs(data_dir)[split]
    if folder is None:
        raise FileNotFoundError(f"no {split} split in {data_dir}")
    results = {}
    for name, pre in PERTURBATIONS.items():
        ds = load_split(folder, meta["image_size"], eval_limit, pre=pre)
        loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
        results[name] = compute_metrics(*predict_probs(model, loader, device))
    return results


def plot_robustness(per_model: dict[str, dict[str, dict]], path: Path, metric: str = "roc_auc") -> None:
    names = list(PERTURBATIONS)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.8 / max(1, len(per_model))
    for i, (model, res) in enumerate(per_model.items()):
        vals = [res[n][metric] or 0 for n in names]
        ax.bar(np.arange(len(names)) + i * width, vals, width, label=model)
    ax.set_xticks(np.arange(len(names)) + 0.4 - width / 2, names, rotation=25, ha="right")
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_ylim(0.4, 1.0)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Score detectors on compressed, blurred, resized and noisy images.")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--eval-limit", type=int, default=2000, help="max images per class (default 2000)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_model: dict[str, dict[str, dict]] = {}
    for ckpt in args.checkpoints:
        name = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
        per_model[name] = evaluate_robustness(
            ckpt, args.data_dir, args.split, args.eval_limit, args.batch_size, args.num_workers
        )
        print(
            f"\n{name}\n"
            + markdown_table(per_model[name], ("accuracy", "f1", "roc_auc")).replace("| Model |", "| Change |")
        )

    (out / "robustness.json").write_text(json.dumps(per_model, indent=2))
    auc = {m: {p: {"roc_auc": r[p]["roc_auc"]} for p in PERTURBATIONS} for m, r in per_model.items()}
    lines = ["| Change | " + " | ".join(per_model) + " |", "|---" * (len(per_model) + 1) + "|"]
    for p in PERTURBATIONS:
        lines.append(f"| {p} | " + " | ".join(f"{auc[m][p]['roc_auc']:.4f}" for m in per_model) + " |")
    (out / "robustness.md").write_text("ROC-AUC after each change\n\n" + "\n".join(lines) + "\n")
    plot_robustness(per_model, out / "robustness.png")


if __name__ == "__main__":
    main()

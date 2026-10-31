"""Classical baseline: logistic regression on the azimuthally averaged Fourier spectrum.

Follows the idea in Durall et al., "Watch your Up-Convolution" (CVPR 2020): upsampling layers in
image generators distort the high-frequency end of the spectrum, so a 1-D profile of spectral energy
against frequency already separates many fakes from real photos. It needs no GPU and gives the deep
models a fair, simple point of comparison (``fakescope-baseline``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import RealFakeFolder, balanced_indices, find_split_dirs
from .evaluate import compute_metrics


def radial_profile(grey: np.ndarray, n_bins: int) -> np.ndarray:
    """Mean log-magnitude of the centred 2-D spectrum in ``n_bins`` rings from low to high frequency."""
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(grey))))
    h, w = spectrum.shape
    yy, xx = np.indices((h, w))
    r = np.hypot(yy - h / 2, xx - w / 2)
    bins = np.minimum((r / r.max() * n_bins).astype(int), n_bins - 1)
    sums = np.bincount(bins.ravel(), spectrum.ravel(), minlength=n_bins)
    counts = np.bincount(bins.ravel(), minlength=n_bins)
    return sums / np.maximum(counts, 1)


def spectral_features(folder: Path, image_size: int, n_bins: int, limit: int | None, seed: int = 0):
    ds = RealFakeFolder(folder)
    idx = balanced_indices(ds.targets, limit, seed)
    X = np.empty((len(idx), n_bins))
    for row, i in enumerate(idx):
        path, _ = ds.samples[i]
        grey = Image.open(path).convert("L").resize((image_size, image_size), Image.BICUBIC)
        X[row] = radial_profile(np.asarray(grey, dtype=np.float64), n_bins)
    return X, np.asarray([ds.targets[i] for i in idx])


def run_baseline(
    data_dir: str,
    image_size: int = 32,
    n_bins: int | None = None,
    limit: int | None = None,
    eval_limit: int | None = None,
    seed: int = 0,
) -> dict:
    dirs = find_split_dirs(data_dir)
    if dirs["test"] is None:
        raise FileNotFoundError(f"the baseline needs a test/ split in {data_dir}")
    n_bins = n_bins or image_size // 2
    X_tr, y_tr = spectral_features(dirs["train"], image_size, n_bins, limit, seed)
    X_te, y_te = spectral_features(dirs["test"], image_size, n_bins, eval_limit, seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(X_tr, y_tr)
    return compute_metrics(y_te, clf.predict_proba(X_te)[:, 1])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Spectral logistic-regression baseline.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--image-size", type=int, default=32)
    ap.add_argument("--bins", type=int, default=None, help="default: image size / 2")
    ap.add_argument("--limit", type=int, default=None, help="max training images per class")
    ap.add_argument("--eval-limit", type=int, default=None, help="max test images per class")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args(argv)
    m = run_baseline(a.data_dir, a.image_size, a.bins, a.limit, a.eval_limit)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_spectral.json").write_text(json.dumps(m, indent=2))
    print(json.dumps({k: v for k, v in m.items() if k != "confusion_matrix"}, indent=2))


if __name__ == "__main__":
    main()

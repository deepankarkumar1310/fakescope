"""Download the datasets with kagglehub (``fakescope-download``).

Public Kaggle datasets download without an account in recent kagglehub versions; if yours asks for
credentials, put your kaggle.json in ~/.kaggle/ (Kaggle -> Settings -> Create New Token).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import FAKE_NAMES, REAL_NAMES

DATASETS = {
    # 60k real CIFAR-10 images + 60k Stable Diffusion v1.4 images, 32x32 (Bird & Lotfi, 2024).
    "cifake": "birdy654/cifake-real-and-ai-generated-synthetic-images",
    # 70k real FFHQ faces + 70k StyleGAN faces, 256x256.
    "faces": "xhlulu/140k-real-and-fake-faces",
}


def find_data_root(base: str | Path) -> Path:
    """The first folder under ``base`` with a train/ sub-folder that holds real and fake folders."""
    base = Path(base)
    for candidate in [base, *sorted(p for p in base.rglob("*") if p.is_dir())]:
        train = candidate / "train"
        if train.is_dir():
            names = {p.name.lower() for p in train.iterdir() if p.is_dir()}
            if names & REAL_NAMES and names & FAKE_NAMES:
                return candidate
    raise FileNotFoundError(f"no train/{{real,fake}} layout under {base}")


def download(name: str) -> Path:
    import kagglehub

    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(DATASETS)}")
    return find_data_root(kagglehub.dataset_download(DATASETS[name]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Download a real-vs-fake dataset and print its --data-dir.")
    ap.add_argument("dataset", choices=list(DATASETS))
    print(download(ap.parse_args(argv).dataset))


if __name__ == "__main__":
    main()

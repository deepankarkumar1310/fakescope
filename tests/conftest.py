"""A tiny synthetic real-vs-fake dataset for tests.

"Real" images are smooth random gradients; "fake" ones carry a faint checkerboard, the kind of
periodic artefact that upsampling layers leave behind. This only checks that the code runs end to
end. It says nothing about accuracy on real data.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _real(rng, size):
    yy, xx = np.mgrid[0:size, 0:size] / size
    base = np.stack([rng.uniform() * xx + rng.uniform() * yy for _ in range(3)], axis=-1)
    return np.uint8(np.clip(base / 2 + rng.normal(0, 0.02, base.shape), 0, 1) * 255)


def _fake(rng, size):
    img = _real(rng, size).astype(float)
    checker = (np.indices((size, size)).sum(0) % 2)[..., None] * 24.0
    return np.uint8(np.clip(img + checker, 0, 255))


def make_dataset(
    root: Path,
    n_per_class: int = 12,
    size: int = 32,
    splits=("train", "test"),
    real_name: str = "REAL",
    fake_name: str = "FAKE",
) -> Path:
    rng = np.random.default_rng(0)
    for split in splits:
        for name, maker in ((real_name, _real), (fake_name, _fake)):
            folder = root / split / name
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_class):
                Image.fromarray(maker(rng, size)).save(folder / f"{i}.png")
    return root


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    return make_dataset(tmp_path / "data")

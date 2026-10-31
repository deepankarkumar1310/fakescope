"""Loading real-vs-fake image folders.

Expected layout (CIFAKE and the 140k Real and Fake Faces dataset both use it)::

    data_dir/
        train/{REAL,FAKE}/...
        val/{REAL,FAKE}/...     optional, also "valid" or "validation"
        test/{REAL,FAKE}/...    optional

Folder names are matched without regard to case. Real images are always label 0, fake are label 1.
"""

from __future__ import annotations

import copy
import os
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASSES = ("REAL", "FAKE")
REAL_NAMES = {"real", "0_real", "authentic", "original"}
FAKE_NAMES = {"fake", "1_fake", "ai", "synthetic", "generated"}
VAL_DIR_NAMES = ("val", "valid", "validation")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(image_size: int, train: bool = False, pre: Callable | None = None) -> transforms.Compose:
    """Resize, (flip if training), to tensor, normalise.

    Only a horizontal flip is used for augmentation: colour jitter, crops and blur can erase the
    generator artefacts the detector is meant to find. ``pre`` is applied to the PIL image first
    (used by the robustness tests to add JPEG compression, blur and so on).
    """
    steps: list = []
    if pre is not None:
        steps.append(pre)
    steps.append(transforms.Resize((image_size, image_size), antialias=True))
    if train:
        steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class RealFakeFolder(datasets.ImageFolder):
    """ImageFolder that maps real -> 0 and fake -> 1 whatever the sub-folder names or their order."""

    def find_classes(self, directory: str | os.PathLike) -> tuple[list[str], dict[str, int]]:
        mapping: dict[str, int] = {}
        for entry in sorted(os.scandir(directory), key=lambda e: e.name):
            if not entry.is_dir():
                continue
            key = entry.name.lower()
            if key in REAL_NAMES:
                mapping[entry.name] = 0
            elif key in FAKE_NAMES:
                mapping[entry.name] = 1
        if set(mapping.values()) != {0, 1}:
            raise FileNotFoundError(
                f"{directory} needs one sub-folder of real images and one of fake images (e.g. REAL/ and FAKE/)"
            )
        return list(CLASSES), mapping


def find_split_dirs(data_dir: str | os.PathLike) -> dict[str, Path | None]:
    root = Path(data_dir)
    train = root / "train"
    if not train.is_dir():
        raise FileNotFoundError(f"no train/ folder in {root}")
    val = next((root / n for n in VAL_DIR_NAMES if (root / n).is_dir()), None)
    test = root / "test"
    return {"train": train, "val": val, "test": test if test.is_dir() else None}


def balanced_indices(targets: list[int], limit_per_class: int | None, seed: int = 0) -> list[int]:
    """Up to ``limit_per_class`` random indices of each class (all indices when the limit is None)."""
    if limit_per_class is None:
        return list(range(len(targets)))
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for i, t in enumerate(targets):
        by_class.setdefault(t, []).append(i)
    chosen: list[int] = []
    for t in sorted(by_class):
        idx = by_class[t]
        rng.shuffle(idx)
        chosen += idx[:limit_per_class]
    return sorted(chosen)


def stratified_split(
    targets: list[int], indices: list[int], fraction: float, seed: int = 0
) -> tuple[list[int], list[int]]:
    """Split ``indices`` into (train, val) keeping the class balance; at least one val image per class."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for i in indices:
        by_class.setdefault(targets[i], []).append(i)
    train, val = [], []
    for t in sorted(by_class):
        idx = by_class[t]
        rng.shuffle(idx)
        n_val = max(1, round(len(idx) * fraction))
        val += idx[:n_val]
        train += idx[n_val:]
    return sorted(train), sorted(val)


def load_split(
    folder: Path, image_size: int, limit_per_class: int | None = None, seed: int = 0, pre: Callable | None = None
) -> Subset:
    """An evaluation view of one split folder (no augmentation), optionally sub-sampled."""
    ds = RealFakeFolder(folder, transform=build_transform(image_size, pre=pre))
    return Subset(ds, balanced_indices(ds.targets, limit_per_class, seed))


@dataclass
class Loaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader | None
    sizes: dict[str, int] = field(default_factory=dict)


def _loader(ds, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def make_loaders(
    data_dir: str | os.PathLike,
    image_size: int,
    batch_size: int = 128,
    val_fraction: float = 0.1,
    limit: int | None = None,
    eval_limit: int | None = None,
    num_workers: int = 2,
    seed: int = 0,
) -> Loaders:
    """Train / validation / test loaders.

    ``limit`` caps the training images per class, ``eval_limit`` the validation and test images per
    class. Without a val/ folder, a stratified ``val_fraction`` of train/ is held out (using the
    evaluation transform, so no augmentation leaks into validation).
    """
    dirs = find_split_dirs(data_dir)
    train_full = RealFakeFolder(dirs["train"], transform=build_transform(image_size, train=True))
    pool = balanced_indices(train_full.targets, limit, seed)

    if dirs["val"] is not None:
        train_set = Subset(train_full, pool)
        val_set = load_split(dirs["val"], image_size, eval_limit, seed)
    else:
        train_idx, val_idx = stratified_split(train_full.targets, pool, val_fraction, seed)
        eval_view = copy.copy(train_full)
        eval_view.transform = build_transform(image_size)
        train_set, val_set = Subset(train_full, train_idx), Subset(eval_view, val_idx)

    test_set = load_split(dirs["test"], image_size, eval_limit, seed) if dirs["test"] is not None else None
    sizes = {"train": len(train_set), "val": len(val_set), "test": len(test_set) if test_set else 0}
    return Loaders(
        train=_loader(train_set, batch_size, True, num_workers),
        val=_loader(val_set, batch_size, False, num_workers),
        test=_loader(test_set, batch_size, False, num_workers) if test_set else None,
        sizes=sizes,
    )

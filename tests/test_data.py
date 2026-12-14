import pytest
import torch

from fakescope.data import (
    RealFakeFolder,
    balanced_indices,
    find_split_dirs,
    make_loaders,
    stratified_split,
)

from .conftest import make_dataset


def test_real_is_0_and_fake_is_1_whatever_the_case(tmp_path):
    root = make_dataset(tmp_path, n_per_class=2, splits=("train",), real_name="real", fake_name="Fake")
    ds = RealFakeFolder(root / "train")
    assert ds.classes == ["REAL", "FAKE"]
    for path, label in ds.samples:
        assert label == (1 if "/Fake/" in path else 0)


def test_missing_class_folder_is_an_error(tmp_path):
    (tmp_path / "train" / "REAL").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        RealFakeFolder(tmp_path / "train")


def test_split_dirs(tiny_dataset):
    dirs = find_split_dirs(tiny_dataset)
    assert dirs["train"].name == "train" and dirs["test"].name == "test" and dirs["val"] is None


def test_balanced_indices_caps_each_class():
    targets = [0] * 10 + [1] * 4
    idx = balanced_indices(targets, 3, seed=1)
    assert sorted(targets[i] for i in idx) == [0, 0, 0, 1, 1, 1]
    assert balanced_indices(targets, None) == list(range(14))


def test_stratified_split_keeps_balance_and_is_disjoint():
    targets = [0] * 20 + [1] * 20
    train, val = stratified_split(targets, list(range(40)), 0.25, seed=0)
    assert not set(train) & set(val)
    assert len(train) + len(val) == 40
    assert sum(targets[i] for i in val) == 5 and len(val) == 10


def test_loaders_shapes_and_sizes(tiny_dataset):
    loaders = make_loaders(tiny_dataset, image_size=32, batch_size=8, val_fraction=0.25, num_workers=0)
    assert loaders.sizes == {"train": 18, "val": 6, "test": 24}
    x, y = next(iter(loaders.train))
    assert x.shape == (8, 3, 32, 32) and y.dtype == torch.int64


def test_validation_has_no_augmentation(tiny_dataset):
    loaders = make_loaders(tiny_dataset, image_size=32, batch_size=4, num_workers=0)
    val_ds = loaders.val.dataset
    a, _ = val_ds[0]
    b, _ = val_ds[0]
    assert torch.equal(a, b)
    assert not any("RandomHorizontalFlip" in type(t).__name__ for t in val_ds.dataset.transform.transforms)


def test_degrade_augmentation_only_in_training(tiny_dataset):
    from fakescope.data import RandomDegrade, build_transform

    train_t = build_transform(32, train=True, augment="degrade")
    assert any(isinstance(t, RandomDegrade) for t in train_t.transforms)
    assert not any(isinstance(t, RandomDegrade) for t in build_transform(32, augment="degrade").transforms)
    with pytest.raises(ValueError):
        build_transform(32, augment="nope")
    loaders = make_loaders(tiny_dataset, image_size=32, batch_size=4, num_workers=0, augment="degrade")
    assert not any(isinstance(t, RandomDegrade) for t in loaders.val.dataset.dataset.transform.transforms)


def test_random_degrade_keeps_size_and_mode():
    from PIL import Image

    from fakescope.data import RandomDegrade

    img = Image.new("RGB", (32, 32), (120, 30, 200))
    deg = RandomDegrade(p=1.0, seed=3)
    for _ in range(12):
        out = deg(img)
        assert out.size == (32, 32) and out.mode == "RGB"
    assert RandomDegrade(p=0.0)(img) is img

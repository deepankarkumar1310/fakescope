"""End-to-end runs on the tiny synthetic dataset: training, prediction, Grad-CAM, robustness, baseline."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from fakescope.baseline import radial_profile, run_baseline
from fakescope.gradcam import GradCAM, overlay
from fakescope.models import build_model, load_checkpoint
from fakescope.predict import predict_image
from fakescope.robustness import PERTURBATIONS, evaluate_robustness
from fakescope.train import run_training


@pytest.fixture
def trained(tiny_dataset, tmp_path):
    summary = run_training(
        str(tiny_dataset),
        "dualstream",
        epochs=2,
        batch_size=8,
        out_dir=str(tmp_path / "runs"),
        num_workers=0,
        device="cpu",
    )
    return summary, tmp_path / "runs" / "dualstream"


def test_training_writes_checkpoint_metrics_and_plots(trained):
    summary, out = trained
    assert (out / "dualstream.pt").exists()
    for f in ("summary.json", "history.png", "confusion_test.png", "roc_test.png"):
        assert (out / f).exists()
    saved = json.loads((out / "summary.json").read_text())
    assert saved["test"]["n"] == 24
    assert 1 <= saved["best_epoch"] <= 2
    assert len(saved["history"]) >= 1


@pytest.mark.parametrize("name", ["cnn", "resnet18"])
def test_other_models_train(tiny_dataset, tmp_path, name):
    s = run_training(
        str(tiny_dataset), name, epochs=1, batch_size=8, out_dir=str(tmp_path), num_workers=0, device="cpu"
    )
    assert s["test"]["n"] == 24


def test_predict_image_with_heatmap(trained, tiny_dataset):
    model, meta = load_checkpoint(trained[0]["checkpoint"])
    path = next((tiny_dataset / "test" / "FAKE").iterdir())
    r = predict_image(model, meta, path, heatmap=True)
    assert r["label"] in ("REAL", "FAKE")
    assert 0 <= r["fake_probability"] <= 1
    assert 0 <= r["spatial_weight"] <= 1
    assert r["heatmap"].size == (384, 384)


@pytest.mark.parametrize("name", ["cnn", "resnet18", "dualstream"])
def test_gradcam_maps_are_in_range(name):
    model = build_model(name, 32)
    with GradCAM(model) as cam:
        maps, probs = cam(torch.randn(2, 3, 32, 32), target="real")
    assert maps.shape == (2, 32, 32)
    assert maps.min() >= 0 and maps.max() <= 1
    assert probs.shape == (2,)


def test_overlay_keeps_image_size():
    img = Image.new("RGB", (50, 40), "white")
    assert overlay(img, np.random.rand(8, 8)).size == (50, 40)


def test_perturbations_keep_size_and_mode():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8))
    for name, fn in PERTURBATIONS.items():
        if fn is not None:
            out = fn(img)
            assert out.size == (32, 32) and out.mode == "RGB", name


def test_robustness_runs(trained, tiny_dataset):
    res = evaluate_robustness(trained[0]["checkpoint"], str(tiny_dataset), num_workers=0)
    assert set(res) == set(PERTURBATIONS)
    assert all(r["n"] == 24 for r in res.values())


def test_radial_profile_finds_high_frequency_energy():
    flat = np.full((32, 32), 128.0)
    checker = flat + 40 * (np.indices((32, 32)).sum(0) % 2)
    assert radial_profile(checker, 16)[-1] > radial_profile(flat, 16)[-1]


def test_spectral_baseline_runs(tiny_dataset):
    m = run_baseline(str(tiny_dataset))
    assert m["n"] == 24 and 0 <= m["accuracy"] <= 1

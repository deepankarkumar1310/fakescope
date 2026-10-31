import numpy as np

from fakescope.evaluate import compute_metrics, main, markdown_table
from fakescope.models import build_model, save_checkpoint


def test_perfect_predictions():
    m = compute_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["accuracy"] == m["f1"] == m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


def test_known_confusion_matrix():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.9, 0.1, 0.2, 0.8, 0.3, 0.7])
    m = compute_metrics(y, p)
    assert m["confusion_matrix"] == [[2, 1], [1, 2]]
    assert m["precision"] == m["recall"] == 2 / 3


def test_single_class_has_no_auc():
    m = compute_metrics(np.array([1, 1]), np.array([0.6, 0.7]))
    assert m["roc_auc"] is None and m["accuracy"] == 1.0


def test_markdown_table():
    table = markdown_table({"cnn": {"accuracy": 0.5, "roc_auc": None}}, ("accuracy", "roc_auc"))
    assert table.splitlines()[2] == "| cnn | 0.5000 | n/a |"


def test_compare_command_writes_outputs(tiny_dataset, tmp_path):
    ckpts = []
    for name in ("cnn", "dualstream"):
        save_checkpoint(tmp_path / f"{name}.pt", build_model(name, 32), name, 32)
        ckpts.append(str(tmp_path / f"{name}.pt"))
    out = tmp_path / "results"
    main(["--checkpoints", *ckpts, "--data-dir", str(tiny_dataset), "--out-dir", str(out), "--num-workers", "0"])
    for f in ("comparison.md", "comparison.json", "roc_comparison.png", "confusion_cnn.png"):
        assert (out / f).exists()

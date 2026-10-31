"""Metrics, plots and the model-comparison command (``fakescope-eval``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn import metrics as skm  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from .data import CLASSES, find_split_dirs, load_split  # noqa: E402
from .models import load_checkpoint  # noqa: E402

METRIC_COLUMNS = ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module, loader: DataLoader, device: torch.device | str
) -> tuple[np.ndarray, np.ndarray]:
    """(true labels, predicted probability of FAKE) for every image in the loader."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).float().cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Fake is the positive class. AUC values are None when only one class is present."""
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= threshold).astype(int)
    both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "accuracy": float(skm.accuracy_score(y_true, pred)),
        "precision": float(skm.precision_score(y_true, pred, zero_division=0)),
        "recall": float(skm.recall_score(y_true, pred, zero_division=0)),
        "f1": float(skm.f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(skm.roc_auc_score(y_true, probs)) if both else None,
        "average_precision": float(skm.average_precision_score(y_true, probs)) if both else None,
        "log_loss": float(skm.log_loss(y_true, np.clip(probs, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "confusion_matrix": skm.confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def plot_confusion(cm: list[list[int]], path: str | Path, title: str = "") -> None:
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm_arr, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm_arr):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm_arr.max() / 2 else "black")
    ax.set_xticks([0, 1], [f"pred {c}" for c in CLASSES])
    ax.set_yticks([0, 1], [f"true {c}" for c in CLASSES])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path) -> None:
    """``curves`` maps a label to (true labels, probabilities)."""
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    for label, (y, p) in curves.items():
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = skm.roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{label} (AUC {skm.roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate (real flagged as fake)")
    ax.set_ylabel("True positive rate (fakes caught)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def markdown_table(rows: dict[str, dict], columns=METRIC_COLUMNS) -> str:
    head = "| Model | " + " | ".join(c.replace("_", " ") for c in columns) + " |"
    sep = "|---" * (len(columns) + 1) + "|"
    body = [f"| {name} | " + " | ".join(_fmt(m.get(c)) for c in columns) + " |" for name, m in rows.items()]
    return "\n".join([head, sep, *body])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate and compare trained detectors on one split.")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--eval-limit", type=int, default=None, help="max images per class")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = find_split_dirs(args.data_dir)[args.split]
    if folder is None:
        raise SystemExit(f"no {args.split} split in {args.data_dir}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, curves = {}, {}
    for ckpt in args.checkpoints:
        model, meta = load_checkpoint(ckpt, device)
        loader = DataLoader(
            load_split(folder, meta["image_size"], args.eval_limit),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        y, p = predict_probs(model, loader, device)
        label = meta["model"]
        rows[label] = compute_metrics(y, p)
        curves[label] = (y, p)
        plot_confusion(rows[label]["confusion_matrix"], out / f"confusion_{label}.png", label)
        print(f"{label}: " + ", ".join(f"{k} {_fmt(rows[label][k])}" for k in METRIC_COLUMNS))

    plot_roc(curves, out / "roc_comparison.png")
    (out / "comparison.json").write_text(json.dumps(rows, indent=2))
    table = markdown_table(rows)
    (out / "comparison.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()

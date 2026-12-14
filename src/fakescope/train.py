"""Training loop (``fakescope-train``).

Keeps the checkpoint with the best validation ROC-AUC, stops early when it stops improving, then
scores that checkpoint on the test split and writes metrics, history and plots to ``out_dir``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from .data import AUGMENTATIONS, make_loaders  # noqa: E402
from .evaluate import compute_metrics, plot_confusion, plot_roc, predict_probs  # noqa: E402
from .models import MODEL_NAMES, build_model, count_parameters, load_checkpoint, save_checkpoint  # noqa: E402


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _score(m: dict) -> tuple[float, float]:
    """Validation ranking: ROC-AUC (accuracy if undefined), ties broken by lower log-loss."""
    return (m["roc_auc"] if m["roc_auc"] is not None else m["accuracy"], -m["log_loss"])


def plot_history(history: list[dict], path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(5, 3.4))
    ax1.plot(ep, [h["train_loss"] for h in history], "o-", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["val_accuracy"] for h in history], "s-", color="tab:green", label="val accuracy")
    ax2.plot(ep, [h["val_roc_auc"] or np.nan for h in history], "^-", color="tab:orange", label="val ROC-AUC")
    ax2.set_ylabel("validation score")
    fig.legend(loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_training(
    data_dir: str,
    model_name: str = "dualstream",
    image_size: int = 32,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    limit: int | None = None,
    eval_limit: int | None = None,
    val_fraction: float = 0.1,
    patience: int = 3,
    out_dir: str = "runs",
    pretrained: bool = False,
    num_workers: int = 2,
    seed: int = 0,
    device: str = "auto",
    augment: str = "none",
) -> dict:
    config = {k: v for k, v in locals().items()}
    set_seed(seed)
    dev = get_device(device)
    out = Path(out_dir) / model_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / f"{model_name}.pt"

    loaders = make_loaders(
        data_dir, image_size, batch_size, val_fraction, limit, eval_limit, num_workers, seed, augment
    )
    model = build_model(model_name, image_size, pretrained).to(dev)
    print(f"{model_name}: {count_parameters(model):,} parameters on {dev}; images {loaders.sizes}; augment {augment}")

    criterion = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs * len(loaders.train))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict] = []
    best, stale = (-1.0, -float("inf")), 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total, seen = 0.0, 0
        for x, y in loaders.train:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True).float()
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                loss = criterion(model(x), y)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(y)
            seen += len(y)

        val = compute_metrics(*predict_probs(model, loaders.val, dev))
        row = {
            "epoch": epoch,
            "train_loss": total / seen,
            "val_accuracy": val["accuracy"],
            "val_roc_auc": val["roc_auc"],
            "seconds": round(time.time() - start, 1),
        }
        history.append(row)
        auc = "n/a" if val["roc_auc"] is None else f"{val['roc_auc']:.4f}"
        print(
            f"epoch {epoch:>2}  loss {row['train_loss']:.4f}  val acc {val['accuracy']:.4f}  "
            f"val AUC {auc}  ({row['seconds']}s)"
        )

        if _score(val) > best:
            best, stale = _score(val), 0
            save_checkpoint(
                ckpt_path,
                model,
                model_name,
                image_size,
                epoch=epoch,
                val_metrics=val,
                config={k: (str(v) if isinstance(v, Path) else v) for k, v in config.items()},
            )
        else:
            stale += 1
            if stale >= patience:
                print(f"no improvement for {patience} epochs, stopping")
                break

    summary = {"model": model_name, "checkpoint": str(ckpt_path), "sizes": loaders.sizes, "history": history}
    model, meta = load_checkpoint(ckpt_path, dev)
    summary["best_epoch"] = meta["epoch"]
    summary["val"] = meta["val_metrics"]
    if loaders.test is not None:
        y, p = predict_probs(model, loaders.test, dev)
        summary["test"] = compute_metrics(y, p)
        plot_confusion(summary["test"]["confusion_matrix"], out / "confusion_test.png", f"{model_name} (test)")
        plot_roc({model_name: (y, p)}, out / "roc_test.png")
        t = summary["test"]
        print(f"test: acc {t['accuracy']:.4f}  F1 {t['f1']:.4f}  AUC {t['roc_auc']}")

    plot_history(history, out / "history.png")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train a real-vs-AI image detector.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model", default="dualstream", choices=MODEL_NAMES)
    ap.add_argument("--image-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=None, help="max training images per class")
    ap.add_argument("--eval-limit", type=int, default=None, help="max val/test images per class")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--pretrained", action="store_true", help="ImageNet weights (resnet18 only)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--augment",
        default="none",
        choices=AUGMENTATIONS,
        help="'degrade' blurs, rescales or JPEG-compresses half the training images, for robustness",
    )
    a = ap.parse_args(argv)
    run_training(
        a.data_dir,
        a.model,
        a.image_size,
        a.epochs,
        a.batch_size,
        a.lr,
        a.weight_decay,
        a.limit,
        a.eval_limit,
        a.val_fraction,
        a.patience,
        a.out_dir,
        a.pretrained,
        a.num_workers,
        a.seed,
        a.device,
        a.augment,
    )


if __name__ == "__main__":
    main()

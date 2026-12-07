"""Evaluate a trained checkpoint on the held-out validation split and the official test split.

Writes metrics.json, a confusion matrix, ROC curve, training curves, and a CSV of
per-image test predictions (used later to pick correct/incorrect cases for Grad-CAM).

Example:
    python src/evaluate.py --arch resnet18
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from data import CLASSES, make_loaders, make_splits
from metrics import compute_metrics, predict
from model import build_model


def best_threshold(y, prob):
    """Threshold maximizing balanced accuracy on the validation split."""
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        m = compute_metrics(y, prob, t)
        score = (m["recall"] + m["specificity"]) / 2
        if score > best_score:
            best_t, best_score = t, score
    return float(best_t)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(np.array(cm), display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set(xlabel="epoch", ylabel="weighted cross-entropy", title="Loss")
    axes[1].plot(epochs, [h["train_acc"] for h in history], label="train acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="val acc")
    axes[1].plot(epochs, [h["val_f1"] for h in history], label="val F1")
    axes[1].set(xlabel="epoch", title="Accuracy / F1")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/chest_xray")
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--out", default="outputs")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    out = Path(args.out) / args.arch
    splits = make_splits(args.data, cache=str(Path(args.out) / "splits.json"))
    loaders = make_loaders({k: splits[k] for k in ("val", "test")}, num_workers=args.workers)

    ckpt = torch.load(out / "best.pt", map_location="cpu")
    model = build_model(args.arch, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])

    y_val, p_val = predict(model, loaders["val"])
    y_test, p_test = predict(model, loaders["test"])
    t = best_threshold(y_val, p_val)

    results = {
        "checkpoint_epoch": ckpt["epoch"],
        "val@0.5": compute_metrics(y_val, p_val, 0.5),
        "test@0.5": compute_metrics(y_test, p_test, 0.5),
        "val_tuned_threshold": t,
        "test@tuned": compute_metrics(y_test, p_test, t),
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    plot_confusion(results["test@0.5"]["confusion_matrix"], f"{args.arch} test (t=0.5)", out / "confusion_test.png")
    plot_confusion(results["test@tuned"]["confusion_matrix"], f"{args.arch} test (t={t:.2f})", out / "confusion_test_tuned.png")

    fpr, tpr, _ = roc_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, label=f"AUC = {results['test@0.5']['auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="false positive rate", ylabel="true positive rate", title=f"{args.arch} test ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "roc_test.png", dpi=150)
    plt.close(fig)

    history = json.loads((out / "history.json").read_text())
    plot_history(history, out / "training_curves.png")

    pd.DataFrame({
        "path": splits["test"]["paths"],
        "label": y_test,
        "prob_pneumonia": p_test,
        "pred@0.5": (p_test >= 0.5).astype(int),
    }).to_csv(out / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()

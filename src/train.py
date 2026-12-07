"""Fine-tune a pretrained CNN to classify chest X-rays as NORMAL vs PNEUMONIA.

Example:
    python src/train.py --arch resnet18 --epochs 8
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from data import class_weights, make_loaders, make_splits
from metrics import compute_metrics, predict
from model import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/chest_xray")
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "densenet121"])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out) / args.arch
    out.mkdir(parents=True, exist_ok=True)

    splits = make_splits(args.data, seed=args.seed, cache=str(Path(args.out) / "splits.json"))
    for name, s in splits.items():
        print(f"{name}: {len(s['labels'])} images, {sum(s['labels'])} pneumonia")
    loaders = make_loaders(splits, args.img_size, args.batch_size, args.workers)

    model = build_model(args.arch).to(device)
    weights = class_weights(splits["train"]["labels"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best_f1 = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total_loss, correct, seen = time.time(), 0.0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        scheduler.step()

        y_val, p_val = predict(model, loaders["val"], device)
        p = torch.tensor(p_val)
        log_probs = torch.stack([1 - p, p], dim=1).clamp_min(1e-7).log()
        val_loss = nn.functional.nll_loss(log_probs, torch.tensor(y_val), weight=weights.cpu()).item()
        m = compute_metrics(y_val, p_val)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "train_acc": correct / seen,
            "val_loss": val_loss,
            "val_acc": m["accuracy"],
            "val_f1": m["f1"],
            "val_auc": m["auc"],
            "seconds": time.time() - start,
        }
        history.append(row)
        print(json.dumps(row))

        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            torch.save({"arch": args.arch, "state_dict": model.state_dict(), "epoch": epoch}, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))

    print(f"best val F1 {best_f1:.4f}; checkpoint at {out / 'best.pt'}")


if __name__ == "__main__":
    main()

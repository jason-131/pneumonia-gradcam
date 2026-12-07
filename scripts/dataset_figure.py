"""Save a grid of example training X-rays (4 normal, 4 pneumonia) for the project webpage.

Example:
    python scripts/dataset_figure.py --data data/chest_xray --out docs/img/dataset_examples.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/chest_xray")
    p.add_argument("--out", default="docs/img/dataset_examples.png")
    p.add_argument("--seed", type=int, default=3)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    fig, axes = plt.subplots(2, 4, figsize=(8, 4.4))
    for r, cls in enumerate(["NORMAL", "PNEUMONIA"]):
        paths = sorted((Path(args.data) / "train" / cls).glob("*.png"))
        for ax, path in zip(axes[r], rng.choice(paths, 4, replace=False)):
            ax.imshow(Image.open(path), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(cls.capitalize(), fontsize=11)
    fig.suptitle("Training images (resized to 256 x 256 grayscale)", fontsize=11)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)


if __name__ == "__main__":
    main()

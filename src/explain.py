"""Grad-CAM / Grad-CAM++ analysis of the trained model on the official test split.

For every test image, explains the predicted class with both methods, then:
  1. galleries for the four outcome groups (TP, TN, FP, FN at threshold 0.5),
     a contact sheet of every false positive, and the mean heatmap of each group;
  2. "border mass": the share of each heatmap in the outer 10% band of the image, where
     text markers, labels and the image edge sit (a uniform map puts 36% there);
  3. agreement between the two methods (pixel correlation, IoU of the top-10% regions);
  4. the cover-up (deletion) test: hide the top-f% most highlighted pixels and record how
     much the predicted-class probability drops. The baseline hides the same amount of
     area using another image's Grad-CAM map (same blob shape, unrelated location).

Example (from src/, like train.py and evaluate.py):
    python explain.py --arch resnet18 --data ../data/chest_xray --out ../outputs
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

from cam import CAMExtractor
from data import CLASSES, IMAGENET_MEAN, IMAGENET_STD, make_loaders, make_splits
from metrics import compute_metrics
from model import build_model, target_layer

METHODS = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++"}
GROUPS = {
    "TP": "Pneumonia, predicted pneumonia",
    "TN": "Normal, predicted normal",
    "FP": "Normal, predicted pneumonia",
    "FN": "Pneumonia, predicted normal",
}
FRACTIONS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
BORDER = 0.10


def outcome(label, pred):
    return {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[(int(label), int(pred))]


def to_gray(x):
    """Undo ImageNet normalisation; return the first channel as an HxW array in [0, 1]."""
    return (x[0] * IMAGENET_STD[0] + IMAGENET_MEAN[0]).clamp(0, 1).numpy()


def border_mask(size, width=BORDER):
    m = np.ones((size, size), dtype=bool)
    b = int(round(size * width))
    m[b:size - b, b:size - b] = False
    return m


def top_mask(maps: torch.Tensor, frac: float) -> torch.Tensor:
    """Boolean mask of the exact top-`frac` pixels of each map (N, H, W)."""
    n, h, w = maps.shape
    k = int(round(frac * h * w))
    mask = torch.zeros(n, h * w, dtype=torch.bool)
    if k:
        # Tiny noise breaks ties among zero-valued pixels so k is exact and the choice unbiased.
        noisy = maps.flatten(1) + 1e-6 * torch.rand(n, h * w)
        mask.scatter_(1, noisy.topk(k, dim=1).indices, True)
    return mask.view(n, h, w)


@torch.no_grad()
def class_prob(model, x, cls):
    return torch.softmax(model(x), 1).gather(1, cls.view(-1, 1))[:, 0]


def overlay(ax, img, cam=None, title=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    if cam is not None:
        ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)


def gallery(rows, images, maps, df, path, title):
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 2.45 * len(rows)), squeeze=False)
    for r, i in enumerate(rows):
        p = df.prob_pneumonia[i]
        overlay(axes[r, 0], images[i], title=f"#{i}  true {CLASSES[df.label[i]]}\nP(pneumonia) = {p:.3f}")
        for c, (key, name) in enumerate(METHODS.items(), start=1):
            overlay(axes[r, c], images[i], maps[key][i].float().numpy(), title=name if r == 0 else None)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/chest_xray")
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--out", default="outputs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-deletion", action="store_true",
                   help="reuse the cover-up results saved by a previous full run (saves ~13 min of CPU)")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    out = Path(args.out) / args.arch
    fig_dir = out / "gradcam"
    fig_dir.mkdir(parents=True, exist_ok=True)

    splits = make_splits(args.data, cache=str(Path(args.out) / "splits.json"))
    loader = make_loaders({"test": splits["test"]}, batch_size=32, num_workers=args.workers)["test"]

    ckpt = torch.load(out / "best.pt", map_location="cpu")
    model = build_model(args.arch, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # ---- 1. heatmaps for every test image (predicted class) ----
    xs, ys, preds, probs = [], [], [], []
    maps = {k: [] for k in METHODS}
    with CAMExtractor(model, target_layer(model, args.arch)) as ext:
        for x, y in loader:
            r = ext(x)
            xs.append(x)
            ys.append(y)
            preds.append(r["target"])
            probs.append(torch.softmax(r["logits"], 1)[:, 1])
            for k in METHODS:
                maps[k].append(r[k].half())
    X = torch.cat(xs)
    y = torch.cat(ys).numpy()
    pred = torch.cat(preds)
    prob = torch.cat(probs).numpy()
    maps = {k: torch.cat(v) for k, v in maps.items()}
    images = [to_gray(x) for x in X]
    n, size = len(y), X.shape[-1]
    print(f"explained {n} test images")

    df = pd.DataFrame({
        "path": splits["test"]["paths"],
        "label": y,
        "pred": pred.numpy(),
        "prob_pneumonia": prob,
    })
    df["group"] = [outcome(a, b) for a, b in zip(df.label, df.pred)]
    idx = {g: np.flatnonzero(df.group.values == g) for g in GROUPS}
    print({g: len(v) for g, v in idx.items()})

    # ---- 2. border mass, agreement ----
    bmask = torch.from_numpy(border_mask(size))
    top10 = {k: top_mask(m.float(), 0.10) for k, m in maps.items()}
    for k, m in maps.items():
        m = m.float()
        mass = m.flatten(1).sum(1).clamp_min(1e-12)
        df[f"{k}_border_mass"] = ((m * bmask).flatten(1).sum(1) / mass).numpy()
        df[f"{k}_empty"] = (m.flatten(1).amax(1) == 0).numpy()
        # Where the single hottest pixel is (0..1 coordinates), and whether it is in the border band.
        peak = m.flatten(1).argmax(1)
        df[f"{k}_peak_x"] = ((peak % size).float() / size).numpy()
        df[f"{k}_peak_y"] = ((peak // size).float() / size).numpy()
        df[f"{k}_peak_in_border"] = bmask.flatten()[peak].numpy()
    a = maps["gradcam"].float().flatten(1)
    b = maps["gradcampp"].float().flatten(1)
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    df["method_corr"] = ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)).numpy()
    inter = (top10["gradcam"] & top10["gradcampp"]).flatten(1).sum(1)
    union = (top10["gradcam"] | top10["gradcampp"]).flatten(1).sum(1)
    df["top10_iou"] = (inter / union).numpy()

    # ---- 3. cover-up (deletion) test ----
    perm = torch.from_numpy(rng.permutation(n))
    # A derangement: no image may be masked with its own map.
    while (perm == torch.arange(n)).any():
        perm = torch.from_numpy(rng.permutation(n))
    def deletion_map(key, rows):
        """Maps used by the cover-up test; "shuffled" is another image's Grad-CAM map."""
        src = perm[rows] if key == "shuffled" else rows
        return maps["gradcam" if key == "shuffled" else key][src].float()

    keys = [*METHODS, "shuffled"]
    prev_summary = None
    if args.skip_deletion:
        prev = pd.read_csv(out / "cam_per_image.csv")
        assert list(prev.path) == list(df.path), "saved results are for a different test list"
        for col in prev.columns:
            if any(col.startswith(f"{k}_{m}") for k in keys for m in ("drop", "flip", "aopc")):
                df[col] = prev[col].values
        prev_summary = json.loads((out / "cam_metrics.json").read_text())
        print("reusing saved cover-up results")
    curves = None if args.skip_deletion else {k: np.zeros((len(FRACTIONS), n)) for k in keys}
    for key in ([] if args.skip_deletion else keys):
        m = deletion_map(key, slice(None))
        for fi, f in enumerate(FRACTIONS):
            ps = []
            for s in range(0, n, 64):
                mask = top_mask(m[s:s + 64], f)[:, None]
                # Hidden pixels are set to 0 in normalised space, i.e. the ImageNet mean grey.
                xm = X[s:s + 64].masked_fill(mask, 0.0)
                ps.append(class_prob(model, xm, pred[s:s + 64]))
            curves[key][fi] = torch.cat(ps).numpy()
        print(f"deletion test done: {key}")
    for key in ([] if args.skip_deletion else keys):
        base = curves["gradcam"][0]
        for f in (0.1, 0.2):
            fi = FRACTIONS.index(f)
            df[f"{key}_drop{int(f * 100)}"] = base - curves[key][fi]
            df[f"{key}_flip{int(f * 100)}"] = curves[key][fi] < 0.5
        # Area over the deletion curve (mean drop across fractions): higher = more faithful map.
        df[f"{key}_aopc"] = (base[None] - curves[key][1:]).mean(0)

    # ---- 4. border intervention: grey out the outer band of every test image ----
    # If the false positives come from markers / edges rather than the lungs, hiding the
    # border should remove many of them while leaving the true positives alone.
    # Grey (the fill the cover-up test uses) turned out to look like pneumonia to the model, so the
    # border is also hidden with black, which is what X-ray backgrounds already are, and removed
    # outright by cropping the centre and resizing it back to full size.
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    black = (-mean / std)[None]  # pixel value 0 after normalisation

    def pneumonia_probs(transform):
        ps = []
        for s in range(0, n, 64):
            xb = transform(X[s:s + 64])
            ps.append(class_prob(model, xb, torch.ones(len(xb), dtype=torch.long)))
        return torch.cat(ps).numpy()

    def hide(region, fill):
        hidden = torch.from_numpy(region)[None, None]
        return lambda xb: torch.where(hidden, black if fill == "black" else torch.zeros(1), xb)

    def crop(frac):
        b = int(round(size * frac))
        return lambda xb: torch.nn.functional.interpolate(
            xb[..., b:size - b, b:size - b], size=(size, size), mode="bilinear", align_corners=False)

    left_band = np.zeros((size, size), dtype=bool)
    left_band[:, : int(round(size * 0.15))] = True
    variants = {}
    for fill in ("grey", "black"):
        variants[f"border10_{fill}"] = (hide(border_mask(size, 0.10), fill), float(border_mask(size, 0.10).mean()))
        variants[f"border15_{fill}"] = (hide(border_mask(size, 0.15), fill), float(border_mask(size, 0.15).mean()))
        variants[f"left15_{fill}"] = (hide(left_band, fill), float(left_band.mean()))
    # crop04 keeps 85% of the area: inside the RandomResizedCrop range used in training.
    variants["crop04"] = (crop(0.04), float(border_mask(size, 0.04).mean()))
    variants["border04_black"] = (hide(border_mask(size, 0.04), "black"), float(border_mask(size, 0.04).mean()))
    variants["crop10"] = (crop(0.10), float(border_mask(size, 0.10).mean()))
    variants["crop15"] = (crop(0.15), float(border_mask(size, 0.15).mean()))

    border_test = {"original": compute_metrics(y, prob)}
    for name, (transform, hidden_fraction) in variants.items():
        pb = pneumonia_probs(transform)
        df[f"prob_{name}"] = pb
        border_test[name] = compute_metrics(y, pb)
        border_test[name]["hidden_fraction"] = hidden_fraction
        # How each original outcome group moves (mean P(pneumonia) before -> after).
        border_test[name]["mean_prob_by_group"] = {
            g: [float(prob[v].mean()), float(pb[v].mean())] for g, v in idx.items() if len(v)}
    print("border test:", json.dumps({k: {m: v[m] for m in ("accuracy", "recall", "specificity", "auc", "confusion_matrix", "mean_prob_by_group") if m in v}
                                      for k, v in border_test.items()}, indent=1))

    df.to_csv(out / "cam_per_image.csv", index=False)

    # ---- summary ----
    def summarise(rows):
        s = {"n": int(len(rows))}
        for k in METHODS:
            s[f"{k}_border_mass"] = float(df[f"{k}_border_mass"].values[rows].mean())
            s[f"{k}_empty_maps"] = int(df[f"{k}_empty"].values[rows].sum())
            s[f"{k}_peak_in_border"] = float(df[f"{k}_peak_in_border"].values[rows].mean())
        s["method_corr"] = float(df.method_corr.values[rows].mean())
        s["top10_iou"] = float(df.top10_iou.values[rows].mean())
        for key in keys:
            s[f"{key}_drop10"] = float(df[f"{key}_drop10"].values[rows].mean())
            s[f"{key}_drop20"] = float(df[f"{key}_drop20"].values[rows].mean())
            s[f"{key}_flip20"] = float(df[f"{key}_flip20"].values[rows].mean())
            s[f"{key}_aopc"] = float(df[f"{key}_aopc"].values[rows].mean())
            if curves is not None:
                s[f"{key}_curve"] = [float(v) for v in curves[key][:, rows].mean(1)]
        return s

    summary = {
        "fractions": FRACTIONS,
        "border_width": BORDER,
        "uniform_border_mass": float(bmask.float().mean()),
        "border_test": border_test,
        "all": summarise(np.arange(n)),
        **{g: summarise(v) for g, v in idx.items() if len(v)},
    }
    if prev_summary is not None:
        for g in ("all", *GROUPS):
            if g in summary:
                for key in keys:
                    summary[g][f"{key}_curve"] = prev_summary[g][f"{key}_curve"]
    (out / "cam_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({g: {k: v for k, v in s.items() if not k.endswith("curve")}
                      for g, s in summary.items() if isinstance(s, dict) and g != "border_test"}, indent=2))

    # ---- figures ----
    # Galleries: a fixed random draw per group, plus the most confident false positives.
    picks = {
        "TP": rng.choice(idx["TP"], 3, replace=False),
        "TN": rng.choice(idx["TN"], 3, replace=False),
        "FN": idx["FN"],
    }
    fp_sorted = idx["FP"][np.argsort(-prob[idx["FP"]])]
    picks["FP_confident"] = fp_sorted[:4]
    picks["FP_random"] = rng.choice(fp_sorted[4:], 4, replace=False)
    for name, rows in picks.items():
        g = name.split("_")[0]
        label = GROUPS[g] + (" (most confident)" if name == "FP_confident" else "")
        gallery(rows, images, maps, df, fig_dir / f"gallery_{name}.png", f"{g}: {label}")

    # Contact sheet: every false positive, Grad-CAM++ overlay.
    cols = 10
    rows_n = int(np.ceil(len(fp_sorted) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 1.3, rows_n * 1.45))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, fp_sorted):
        overlay(ax, images[i], maps["gradcampp"][i].float().numpy(), title=f"{prob[i]:.2f}")
    fig.suptitle(f"All {len(fp_sorted)} false positives (normal X-rays called pneumonia), Grad-CAM++, "
                 "sorted by P(pneumonia)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fp_contact_sheet.png", dpi=110)
    plt.close(fig)

    # Mean heatmap per group.
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
    mean_img = np.mean(images, axis=0)
    for c, g in enumerate(GROUPS):
        for r, (k, name) in enumerate(METHODS.items()):
            ax = axes[r, c]
            if len(idx[g]):
                overlay(ax, mean_img, maps[k][idx[g]].float().mean(0).numpy())
            if r == 0:
                ax.set_title(f"{g} (n={len(idx[g])})\n{GROUPS[g]}", fontsize=8)
            if c == 0:
                ax.set_ylabel(name)
    fig.suptitle("Mean heatmap per outcome group (over the mean test X-ray)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "mean_maps.png", dpi=130)
    plt.close(fig)

    # Deletion curves.
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    styles = {"gradcam": ("Grad-CAM", "-"), "gradcampp": ("Grad-CAM++", "-"), "shuffled": ("another image's map", "--")}
    for ax, g in zip(axes, ("all", "TP", "FP")):
        for key, (name, ls) in styles.items():
            ax.plot([f * 100 for f in FRACTIONS], summary[g][f"{key}_curve"], ls, marker="o", ms=3, label=name)
        ax.set(title=f"{g} (n={summary[g]['n']})", xlabel="% of image hidden (most highlighted first)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("P(predicted class)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Cover-up test: hiding the highlighted region vs. an unrelated region of the same size", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "deletion_curves.png", dpi=140)
    plt.close(fig)

    # Cover-up illustration: the confident (P > 0.9) false positive whose Grad-CAM++ top 20%
    # matters most. A hand-picked example, labelled as such; the curves above are the averages.
    confident_fp = df.index[(df.group == "FP") & (df.prob_pneumonia > 0.9)]
    i = int(df.loc[confident_fp, "gradcampp_drop20"].idxmax())
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.6))
    overlay(axes[0], images[i], title=f"#{i} normal, P(pneu)={prob[i]:.3f}")
    overlay(axes[1], images[i], maps["gradcampp"][i].float().numpy(), title="Grad-CAM++")
    for ax, (key, name) in zip(axes[2:], (("gradcampp", "top 20% hidden"), ("shuffled", "unrelated 20% hidden"))):
        mask_t = top_mask(deletion_map(key, [i]), 0.2)
        p_masked = float(class_prob(model, X[i:i + 1].masked_fill(mask_t[:, None], 0.0), torch.tensor([1])))
        mask = mask_t[0].numpy()
        shown = np.where(mask, IMAGENET_MEAN[0], images[i])  # what the model sees: mean grey
        overlay(ax, shown, title=f"{name}\nP(pneu)={p_masked:.3f}")
    fig.tight_layout()
    fig.savefig(fig_dir / "coverup_example.png", dpi=140)
    plt.close(fig)
    # Border test: specificity under each way of removing the image border.
    rows = [
        ("original", "Original image"),
        ("crop04", "Crop 4% per side, resize (85% of area kept)"),
        ("border04_black", "Black out outer 4%"),
        ("left15_black", "Black out left 15% (\"R\" marker side)"),
        ("left15_grey", "Grey out left 15%"),
        ("border10_black", "Black out outer 10%"),
        ("border10_grey", "Grey out outer 10%"),
        ("crop10", "Crop 10% per side, resize"),
        ("border15_black", "Black out outer 15%"),
        ("crop15", "Crop 15% per side, resize"),
    ]
    rows = [(k, name) for k, name in rows if k in border_test]
    spec = [border_test[k]["specificity"] * 100 for k, _ in rows]
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(rows) + 1.3))
    ypos = np.arange(len(rows))[::-1]
    colors = ["#9a9a9a" if k == "original" else "#257de0" for k, _ in rows]
    ax.barh(ypos, spec, height=0.55, color=colors)
    for yy, v, (k, _) in zip(ypos, spec, rows):
        ax.text(v + 1, yy, f"{v:.0f}%", va="center", fontsize=9, color="#191919")
    ax.set_yticks(ypos, [f"{name}   AUC {border_test[k]['auc']:.3f}" for k, name in rows], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Specificity: % of the 234 normal test X-rays called normal (threshold 0.5)", fontsize=9)
    fig.suptitle("Removing the image border makes normal X-rays look like pneumonia\n"
                 "(recall stays 99.7–100% in every row)", fontsize=10, x=0.02, ha="left")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "border_test.png", dpi=150)
    plt.close(fig)
    print(f"figures in {fig_dir}")


if __name__ == "__main__":
    main()

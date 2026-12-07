"""Download the Kermany et al. chest X-ray pneumonia dataset and unpack it to image folders.

Source: Hugging Face mirror `hf-vision/chest-xray-pneumonia` (the same 5,856 images as the
Kaggle "Chest X-Ray Images (Pneumonia)" dataset, original train/val/test split).

Images are resized to 256x256 grayscale PNGs on extraction so that CPU training is not
bottlenecked by decoding the full-resolution (~1-2k px) JPEGs every epoch.

Output layout:
    data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/<index>.png
"""
import argparse
import io
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

REPO = "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/main/data"
SHARDS = {
    "train": [f"train-{i:05d}-of-00007.parquet" for i in range(7)],
    "val": ["validation-00000-of-00001.parquet"],
    "test": ["test-00000-of-00001.parquet"],
}
CLASSES = ["NORMAL", "PNEUMONIA"]


def download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    print(f"downloading {url}")
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data")
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    raw_dir = Path(args.root) / "raw"
    out_dir = Path(args.root) / "chest_xray"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for split, shards in SHARDS.items():
        counts = {c: 0 for c in CLASSES}
        idx = 0
        for shard in shards:
            path = raw_dir / shard
            download(f"{REPO}/{shard}", path)
            table = pq.read_table(path)
            images = table.column("image").to_pylist()
            labels = table.column("label").to_pylist()
            for img, label in zip(images, labels):
                cls = CLASSES[label]
                dest = out_dir / split / cls / f"{idx:05d}.png"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    im = Image.open(io.BytesIO(img["bytes"])).convert("L")
                    im.resize((args.size, args.size), Image.BILINEAR).save(dest)
                counts[cls] += 1
                idx += 1
        print(f"{split}: {counts}")


if __name__ == "__main__":
    main()

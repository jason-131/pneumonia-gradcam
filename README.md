# Explainable Pneumonia Detection with Grad-CAM and Grad-CAM++

CS 566 course project (Jason Chen, Fall 2026). A ResNet-18 classifies chest X-rays as NORMAL or
PNEUMONIA; Grad-CAM and Grad-CAM++ heatmaps (implemented from the papers) show which image
regions drive each prediction, and cover-up and border-removal tests check what the heatmaps suggest.

Project webpage: `docs/index.html` (served with GitHub Pages from the `docs/` folder).

## Main results

- Test ROC AUC 0.984, accuracy 90.1%, recall 99.7%, specificity 73.9% (61 of 234 normals called pneumonia).
- Hiding the top 10% of a heatmap lowers confidence about 2.5x more than hiding an unrelated region
  of the same size; Grad-CAM is slightly more faithful than Grad-CAM++.
- False positives often focus on the image border (hottest pixel in the outer band: 54% vs 1% for true negatives).
- Removing the border in any way (grey, black, or crop-and-resize) turns normal predictions into
  pneumonia: a 4% crop drops specificity from 74% to 50%; a 15% crop to 1%.

## Layout

```
scripts/download_data.py    download the dataset and unpack it to data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}
scripts/dataset_figure.py   example-image grid for the webpage
src/data.py                 train/val re-split, transforms, DataLoaders, class weights
src/model.py                ResNet-18 / DenseNet-121 with a 2-class head; Grad-CAM target layers
src/metrics.py              prediction loop and metrics (accuracy, precision, recall, specificity, F1, AUC)
src/train.py                fine-tuning loop; saves outputs/<arch>/best.pt and history.json
src/evaluate.py             test-set metrics, confusion matrices, ROC curve, training curves, per-image predictions
src/cam.py                  Grad-CAM and Grad-CAM++
src/explain.py              heatmaps for every test image, galleries, cover-up test, border test
tests/test_cam.py           Grad-CAM == CAM on ResNet-18, batch independence, hook cleanup
outputs/<arch>/             results for each model (gradcam/ holds the explanation figures)
docs/                       project webpage, figures, proposal and mid-term report
```

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux/macOS: .venv/bin/python

.venv/Scripts/python scripts/download_data.py               # ~1.2 GB download
cd src
../.venv/Scripts/python train.py    --arch resnet18 --epochs 8 --data ../data/chest_xray --out ../outputs   # ~1 h on CPU
../.venv/Scripts/python evaluate.py --arch resnet18 --data ../data/chest_xray --out ../outputs
../.venv/Scripts/python explain.py  --arch resnet18 --data ../data/chest_xray --out ../outputs   # ~15 min on CPU
cd ..
.venv/Scripts/python tests/test_cam.py
```

`explain.py --skip-deletion` reuses the saved cover-up results and reruns everything else in about
2 minutes (useful on a low-memory machine).

## Data

Kermany et al. chest X-ray dataset (pediatric, Guangzhou Women and Children's Medical Center),
downloaded from the Hugging Face mirror `hf-vision/chest-xray-pneumonia` (same images and
split as the Kaggle "Chest X-Ray Images (Pneumonia)" set): 5,216 train / 16 val / 624 test.

The official validation split has only 16 images, so it is merged into the training pool and a
stratified 10% is held out for validation. The official test split is never used for training
or model selection.

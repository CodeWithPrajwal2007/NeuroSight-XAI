# NeuroSight-XAI

Hybrid **ResNet50 + Vision Transformer (ViT)** deep learning pipeline for 4-class brain MRI tumor classification, paired with **Grad-CAM** explainability heatmaps.

## Classes

All scripts, splits, and models use these exact 4 class labels from `src/config.py`:

- `0`: `glioma`
- `1`: `meningioma`
- `2`: `pituitary`
- `3`: `notumor`

## Repository Structure

```text
NeuroSight-XAI/
├── data/
│   └── splits/          # Relative-path CSV splits (train.csv, val.csv, test.csv)
├── notebooks/           # Google Colab notebooks (smoke test, training, evaluation)
└── src/
    ├── config.py        # Shared constants (labels, image size, paths)
    ├── dataset.py       # PyTorch Dataset & transforms
    ├── models.py        # NeuroSightModel (resnet, vit, hybrid)
    ├── train.py         # Training loop (Shaurya)
    ├── evaluate.py      # Metrics & confusion matrix (Nikhil)
    └── gradcam.py       # Grad-CAM heatmap generation (Nikhil)
```

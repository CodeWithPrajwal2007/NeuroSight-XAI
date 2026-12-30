from pathlib import Path

# Reproducibility
SEED = 42

# Image & dataset settings
IMG_SIZE = 224
NUM_CLASSES = 4
LABELS = {
    0: "glioma",
    1: "meningioma",
    2: "pituitary",
    3: "notumor",
}
LABEL_TO_IDX = {v: k for k, v in LABELS.items()}

# ImageNet normalization constants (used for 3-channel RGB MRI slices)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT_DIR / "data" / "splits"
WEIGHTS_DIR = ROOT_DIR / "weights"

# Expected checkpoint filenames
WEIGHTS = {
    "resnet": WEIGHTS_DIR / "best_resnet.pth",
    "vit": WEIGHTS_DIR / "best_vit.pth",
    "hybrid": WEIGHTS_DIR / "best_hybrid.pth",
}

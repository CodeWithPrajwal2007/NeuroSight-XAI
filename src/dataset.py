"""PyTorch Dataset and DataLoader utilities for NeuroSight-XAI."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, SPLITS_DIR


class BrainMRIDataset(Dataset):
    """Dataset loading brain MRI slices from a split CSV file."""

    def __init__(self, csv_path: str | Path, transform=None) -> None:
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = int(row["label"])
        return image, label


def get_transforms(img_size: int = IMG_SIZE, is_train: bool = True) -> transforms.Compose:
    """Return torchvision transforms for training or evaluation."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_dataloaders(
    splits_dir: str | Path = SPLITS_DIR,
    batch_size: int = 32,
    num_workers: int = 2,
    img_size: int = IMG_SIZE,
) -> dict[str, DataLoader]:
    """Create train, val, and test DataLoaders from split CSVs."""
    splits_path = Path(splits_dir)
    loaders: dict[str, DataLoader] = {}

    for split in ("train", "val", "test"):
        is_train = split == "train"
        dataset = BrainMRIDataset(
            csv_path=splits_path / f"{split}.csv",
            transform=get_transforms(img_size=img_size, is_train=is_train),
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    return loaders

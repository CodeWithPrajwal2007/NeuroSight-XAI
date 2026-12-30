"""PyTorch Dataset and DataLoader utilities for NeuroSight-XAI."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    LABELS,
    ROOT_DIR,
    SPLITS_DIR,
)


class BrainMRIDataset(Dataset):
    """Dataset loading brain MRI slices from a split CSV file."""

    def __init__(
        self,
        csv_path: str | Path,
        data_dir: str | Path | None = None,
        transform=None,
    ) -> None:
        self.df = pd.read_csv(csv_path)
        self.data_dir = Path(data_dir) if data_dir is not None else ROOT_DIR
        self.transform = transform
        self.labels = LABELS

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        rel_path = Path(row["image_path"])
        img_path = rel_path if rel_path.is_absolute() else self.data_dir / rel_path

        with Image.open(img_path) as img:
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
    data_dir: str | Path | None = None,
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
            data_dir=data_dir,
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

"""Training entry point for NeuroSight-XAI brain MRI classification baselines and hybrid runs."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Allow running either `python -m src.train` or `python src/train.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    LABEL_TO_IDX,
    NUM_CLASSES,
    SEED,
    SPLITS_DIR,
    WEIGHTS,
    WEIGHTS_DIR,
)
from src.models import NeuroSightModel


class _SyntheticMRIDataset(Dataset):
    """Lightweight synthetic dataset for end-to-end training pipeline smoke tests."""

    def __init__(self, num_samples: int = 16, seed: int = SEED) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.randn(num_samples, 3, IMG_SIZE, IMG_SIZE, generator=generator)
        self.targets = torch.randint(0, NUM_CLASSES, (num_samples,), generator=generator)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.targets[idx]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_grad_scaler(use_amp: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def _autocast_context(device: torch.device, use_amp: bool) -> contextlib.AbstractContextManager[Any]:
    if use_amp and device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda")
        return torch.cuda.amp.autocast()
    return contextlib.nullcontext()


def _relative_or_str(path: Path) -> str:
    try:
        return path.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _torch_load_state_dict(ckpt_path: Path, device: torch.device) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"map_location": device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    loaded = torch.load(ckpt_path, **kwargs)
    if isinstance(loaded, dict) and "model_state_dict" in loaded:
        return loaded["model_state_dict"]
    return loaded


def _unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        image_key = next((k for k in ("image", "images", "x", "pixel_values") if k in batch), None)
        label_key = next((k for k in ("label", "labels", "y", "target", "targets") if k in batch), None)
        if image_key is None or label_key is None:
            raise KeyError(f"Unsupported batch dict keys from dataset: {list(batch.keys())}")
        return batch[image_key], batch[label_key]
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]
    raise TypeError(f"Unsupported batch type from DataLoader: {type(batch).__name__}")


def _extract_train_val_loaders(loaders: Any) -> tuple[DataLoader[Any], DataLoader[Any]]:
    if isinstance(loaders, dict):
        if "train" not in loaders or "val" not in loaders:
            raise KeyError(
                f"Expected 'train' and 'val' keys from dataset loader dict, got {list(loaders.keys())}"
            )
        return loaders["train"], loaders["val"]
    if isinstance(loaders, (tuple, list)) and len(loaders) >= 2:
        return loaders[0], loaders[1]
    raise TypeError(f"Unsupported return type from dataset loader factory: {type(loaders).__name__}")


def _call_with_supported_kwargs(fn: Any, candidate_kwargs: dict[str, Any]) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(**filtered)


def _default_transforms() -> tuple[Any, Any]:
    from torchvision import transforms

    train_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, val_tf


def _find_dataset_class(dataset_module: Any) -> type[Dataset] | None:
    preferred_names = ("BrainMRIDataset", "NeuroSightDataset", "MRIDataset")
    for name in preferred_names:
        cls = getattr(dataset_module, name, None)
        if isinstance(cls, type) and issubclass(cls, Dataset):
            return cls
    for _, obj in inspect.getmembers(dataset_module, inspect.isclass):
        if obj.__module__ == dataset_module.__name__ and issubclass(obj, Dataset) and obj is not Dataset:
            return obj
    return None


def build_dataloaders(args: argparse.Namespace) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """Create train and validation DataLoaders via src.dataset or synthetic smoke-test data."""
    if args.smoke_test:
        train_ds = _SyntheticMRIDataset(num_samples=max(8, args.batch_size * 2), seed=args.seed)
        val_ds = _SyntheticMRIDataset(num_samples=max(4, args.batch_size), seed=args.seed + 1)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        return train_loader, val_loader

    try:
        dataset_module = importlib.import_module("src.dataset")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "src/dataset.py is not present yet (waiting on Prathamesh's data/splits PR). "
            "You can still verify the training loop end-to-end with `--smoke-test`."
        ) from exc

    data_dir = Path(args.data_dir) if args.data_dir else None
    if data_dir is not None and not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    train_csv = Path(args.train_csv) if args.train_csv else SPLITS_DIR / "train.csv"
    val_csv = Path(args.val_csv) if args.val_csv else SPLITS_DIR / "val.csv"
    candidate_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "splits_dir": SPLITS_DIR,
        "data_dir": data_dir,
        "train_csv": train_csv,
        "val_csv": val_csv,
        "img_size": IMG_SIZE,
        "seed": args.seed,
        "pin_memory": torch.cuda.is_available(),
    }

    for factory_name in ("get_dataloaders", "build_dataloaders", "create_dataloaders"):
        factory = getattr(dataset_module, factory_name, None)
        if callable(factory):
            loaders = _call_with_supported_kwargs(factory, candidate_kwargs)
            return _extract_train_val_loaders(loaders)

    dataset_cls = _find_dataset_class(dataset_module)
    if dataset_cls is None:
        raise AttributeError(
            "src/dataset.py must expose `get_dataloaders(...)` or a PyTorch `Dataset` subclass."
        )

    for csv_path in (train_csv, val_csv):
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Expected split CSV at {csv_path}. Ensure data/splits/train.csv and val.csv are ready."
            )

    get_transforms = getattr(dataset_module, "get_transforms", None)
    if callable(get_transforms):
        train_tf = _call_with_supported_kwargs(get_transforms, {"split": "train", "is_train": True, "img_size": IMG_SIZE})
        val_tf = _call_with_supported_kwargs(get_transforms, {"split": "val", "is_train": False, "img_size": IMG_SIZE})
    else:
        train_tf, val_tf = _default_transforms()

    train_ds = _call_with_supported_kwargs(
        dataset_cls,
        {
            "csv_path": train_csv,
            "split_csv": train_csv,
            "data_dir": data_dir,
            "transform": train_tf,
            "is_train": True,
        },
    )
    val_ds = _call_with_supported_kwargs(
        dataset_cls,
        {
            "csv_path": val_csv,
            "split_csv": val_csv,
            "data_dir": data_dir,
            "transform": val_tf,
            "is_train": False,
        },
    )
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory
    )
    return train_loader, val_loader


def _compute_class_weights(dataset: Any, device: torch.device) -> torch.Tensor | None:
    """Estimate inverse-frequency class weights from dataset metadata without decoding images."""
    raw_labels: list[Any] | None = None
    for attr in ("targets", "labels"):
        val = getattr(dataset, attr, None)
        if val is not None and not isinstance(val, dict):
            raw_labels = list(val)
            break

    if raw_labels is None:
        df = getattr(dataset, "df", None)
        if df is not None:
            for col in ("label_idx", "target", "label"):
                if hasattr(df, "columns") and col in df.columns:
                    raw_labels = df[col].tolist()
                    break

    if not raw_labels:
        return None

    counts = [0] * NUM_CLASSES
    for item in raw_labels:
        if isinstance(item, str):
            cleaned = item.strip().lower()
            idx = int(cleaned) if cleaned.isdigit() else LABEL_TO_IDX.get(cleaned)
        else:
            idx = int(item)
        if idx is None or not (0 <= idx < NUM_CLASSES):
            return None
        counts[idx] += 1

    if any(c <= 0 for c in counts):
        return None

    total = float(sum(counts))
    weights = [total / (NUM_CLASSES * c) for c in counts]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _build_optimizer(
    model: NeuroSightModel, lr: float, weight_decay: float, backbone_lr_scale: float
) -> torch.optim.Optimizer:
    if backbone_lr_scale == 1.0:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("cnn_stem.", "vit.")):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_scale})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def _build_scheduler(
    optimizer: torch.optim.Optimizer, scheduler_name: str, epochs: int
) -> Any:
    if scheduler_name == "none":
        return None
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=1e-6
        )
    if scheduler_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def _step_scheduler(scheduler: Any, scheduler_name: str, val_loss: float) -> None:
    if scheduler is None:
        return
    if scheduler_name == "plateau":
        scheduler.step(val_loss)
    else:
        scheduler.step()


def _compute_macro_f1(preds: torch.Tensor, targets: torch.Tensor) -> float:
    f1_scores: list[float] = []
    for cls_idx in range(NUM_CLASSES):
        tp = ((preds == cls_idx) & (targets == cls_idx)).sum().item()
        fp = ((preds == cls_idx) & (targets != cls_idx)).sum().item()
        fn = ((preds != cls_idx) & (targets == cls_idx)).sum().item()
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1_scores) / NUM_CLASSES


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any = None,
    use_amp: bool = False,
    grad_clip: float = 1.0,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Run one training or validation epoch and return loss, accuracy, and macro F1."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    grad_ctx = contextlib.nullcontext() if is_train else torch.no_grad()
    with grad_ctx:
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images, targets = _unpack_batch(batch)
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, dtype=torch.long, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with _autocast_context(device, use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss encountered ({loss_val}) during {'train' if is_train else 'val'}.")

            if is_train:
                if scaler is not None and use_amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    optimizer.step()

            batch_size = targets.size(0)
            preds = logits.argmax(dim=1)
            total_loss += loss_val * batch_size
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size
            all_preds.append(preds.detach().cpu())
            all_targets.append(targets.detach().cpu())

    if total_samples == 0:
        raise ValueError("DataLoader yielded 0 samples.")

    cat_preds = torch.cat(all_preds, dim=0)
    cat_targets = torch.cat(all_targets, dim=0)
    return {
        "loss": total_loss / total_samples,
        "acc": total_correct / total_samples,
        "macro_f1": _compute_macro_f1(cat_preds, cat_targets),
        "samples": float(total_samples),
    }


def _is_better_checkpoint(
    metrics: dict[str, float], best_acc: float, best_loss: float, monitor: str
) -> bool:
    if monitor == "val_loss":
        return metrics["loss"] < best_loss
    if metrics["acc"] > best_acc:
        return True
    return metrics["acc"] == best_acc and metrics["loss"] < best_loss


def verify_checkpoint_reload(
    ckpt_path: Path,
    *,
    mode: str,
    vit_name: str,
    proj_dim: int,
    dropout: float,
    device: torch.device,
) -> None:
    """Confirm saved weights reload cleanly into a fresh NeuroSightModel instance."""
    fresh_model = NeuroSightModel(
        mode=mode,
        vit_name=vit_name,
        pretrained=False,
        proj_dim=proj_dim,
        dropout=dropout,
    ).to(device)
    state_dict = _torch_load_state_dict(ckpt_path, device)
    fresh_model.load_state_dict(state_dict, strict=True)
    fresh_model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device)
        out = fresh_model(dummy)
    if tuple(out.shape) != (1, NUM_CLASSES):
        raise RuntimeError(f"Reloaded model output shape {tuple(out.shape)} != (1, {NUM_CLASSES})")


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Train a NeuroSightModel variant and save the best checkpoint + metric history."""
    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")

    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = (not args.no_amp) and device.type == "cuda"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        if args.output:
            ckpt_path = Path(args.output)
        elif args.smoke_test:
            ckpt_path = tmp_path / f"smoke_{args.mode}.pth"
        else:
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            ckpt_path = WEIGHTS[args.mode]
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        if args.history_out:
            history_path = Path(args.history_out)
        elif args.smoke_test:
            history_path = tmp_path / f"smoke_history_{args.mode}.json"
        else:
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            history_path = WEIGHTS_DIR / f"history_{args.mode}.json"
        history_path.parent.mkdir(parents=True, exist_ok=True)

        train_loader, val_loader = build_dataloaders(args)

        model = NeuroSightModel(
            mode=args.mode,
            vit_name=args.vit_name,
            pretrained=not args.no_pretrained,
            proj_dim=args.proj_dim,
            dropout=args.dropout,
        ).to(device)

        class_weights = _compute_class_weights(train_loader.dataset, device) if args.class_weighted else None
        if args.class_weighted and class_weights is None:
            print("[warn] Could not infer class counts from dataset; falling back to unweighted CrossEntropyLoss.")

        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
        optimizer = _build_optimizer(model, args.lr, args.weight_decay, args.backbone_lr_scale)
        scheduler = _build_scheduler(optimizer, args.scheduler, args.epochs)
        scaler = _make_grad_scaler(use_amp)

        print(
            f"[NeuroSight-XAI] mode={args.mode} | device={device} | amp={use_amp} | "
            f"epochs={args.epochs} | batch_size={args.batch_size} | lr={args.lr} | "
            f"ckpt={_relative_or_str(ckpt_path)}"
        )

        best_acc = -1.0
        best_loss = float("inf")
        best_epoch = 0
        epochs_without_improve = 0
        history: list[dict[str, Any]] = []
        train_start = time.time()

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            train_metrics = run_one_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer=optimizer,
                scaler=scaler,
                use_amp=use_amp,
                grad_clip=args.grad_clip,
                max_batches=args.max_batches,
            )
            val_metrics = run_one_epoch(
                model,
                val_loader,
                criterion,
                device,
                optimizer=None,
                use_amp=use_amp,
                max_batches=args.max_batches,
            )
            _step_scheduler(scheduler, args.scheduler, val_metrics["loss"])

            current_lr = float(optimizer.param_groups[-1]["lr"])
            improved = _is_better_checkpoint(val_metrics, best_acc, best_loss, args.monitor)
            if improved:
                best_acc = val_metrics["acc"]
                best_loss = val_metrics["loss"]
                best_epoch = epoch
                epochs_without_improve = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                epochs_without_improve += 1

            elapsed = time.time() - epoch_start
            record = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(train_metrics["loss"], 6),
                "train_acc": round(train_metrics["acc"], 6),
                "train_macro_f1": round(train_metrics["macro_f1"], 6),
                "val_loss": round(val_metrics["loss"], 6),
                "val_acc": round(val_metrics["acc"], 6),
                "val_macro_f1": round(val_metrics["macro_f1"], 6),
                "best_checkpoint": improved,
                "elapsed_sec": round(elapsed, 2),
            }
            history.append(record)

            marker = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:.1f}s) | "
                f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
                f"val_f1={val_metrics['macro_f1']:.4f} | lr={current_lr:.2e}{marker}"
            )

            if args.patience > 0 and epochs_without_improve >= args.patience:
                print(f"[early-stop] No improvement for {args.patience} epochs; stopping at epoch {epoch}.")
                break

        verify_checkpoint_reload(
            ckpt_path,
            mode=args.mode,
            vit_name=args.vit_name,
            proj_dim=args.proj_dim,
            dropout=args.dropout,
            device=device,
        )

        total_time = time.time() - train_start
        summary = {
            "mode": args.mode,
            "vit_name": args.vit_name,
            "pretrained": not args.no_pretrained,
            "smoke_test": args.smoke_test,
            "seed": args.seed,
            "epochs_requested": args.epochs,
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
            "best_val_acc": round(best_acc, 6),
            "best_val_loss": round(best_loss, 6),
            "checkpoint_path": _relative_or_str(ckpt_path),
            "total_time_sec": round(total_time, 2),
            "history": history,
        }
        history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(
            f"[done] Best epoch={best_epoch} | best_val_acc={best_acc:.4f} | "
            f"best_val_loss={best_loss:.4f} | verified reload of {_relative_or_str(ckpt_path)} | "
            f"history={_relative_or_str(history_path)}"
        )
        return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NeuroSight-XAI brain MRI classifiers.")
    parser.add_argument(
        "--mode",
        type=str,
        default="resnet",
        choices=("resnet", "vit", "hybrid"),
        help="Model architecture mode defined in src/models.py.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (defaults to 20, or 1 when --smoke-test is set).",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Base learning rate for AdamW.")
    parser.add_argument(
        "--backbone-lr-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to ResNet/ViT backbone learning rate relative to head/fusion.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=("cosine", "plateau", "none"),
        help="Learning rate scheduler.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="CrossEntropyLoss label smoothing in [0, 1).",
    )
    parser.add_argument(
        "--class-weighted",
        action="store_true",
        help="Use inverse-frequency class weights inferred from training split metadata.",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient norm (<=0 disables).")
    parser.add_argument(
        "--patience",
        type=int,
        default=7,
        help="Early stopping patience in epochs (0 disables early stopping).",
    )
    parser.add_argument(
        "--monitor",
        type=str,
        default="val_acc",
        choices=("val_acc", "val_loss"),
        help="Validation metric used to select the best checkpoint.",
    )
    parser.add_argument("--vit-name", type=str, default="vit_small_patch16_224", help="timm ViT backbone.")
    parser.add_argument("--proj-dim", type=int, default=512, help="Shared projection dimension.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Classifier/fusion dropout rate.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Root directory containing the MRI image folders referenced by split CSVs (forwarded to src.dataset).",
    )
    parser.add_argument(
        "--train-csv",
        type=str,
        default=None,
        help="Path to training split CSV (defaults to data/splits/train.csv via src.config.SPLITS_DIR).",
    )
    parser.add_argument(
        "--val-csv",
        type=str,
        default=None,
        help="Path to validation split CSV (defaults to data/splits/val.csv via src.config.SPLITS_DIR).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional custom checkpoint path (defaults to src.config.WEIGHTS[mode]).",
    )
    parser.add_argument(
        "--history-out",
        type=str,
        default="",
        help="Optional custom JSON history path.",
    )
    parser.add_argument("--device", type=str, default="", help="Force 'cuda' or 'cpu' (auto by default).")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable downloading ImageNet weights (useful for offline smoke tests).",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on batches per epoch for quick 1-epoch sanity runs.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run end-to-end training & checkpoint reload on synthetic tensors (ignores src/dataset.py).",
    )
    args = parser.parse_args(argv)
    if args.epochs is None:
        args.epochs = 1 if args.smoke_test else 20
    return args


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()

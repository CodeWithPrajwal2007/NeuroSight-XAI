"""Evaluation script for NeuroSight-XAI brain MRI classification checkpoints.

Generates precision/recall/F1 metrics, a classification report, a confusion
matrix heatmap PNG, a JSON summary, and per-sample predictions CSV.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

# Allow running either `python -m src.evaluate` or `python src/evaluate.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from src.config import (
    IMG_SIZE,
    LABELS,
    NUM_CLASSES,
    SEED,
    SPLITS_DIR,
    WEIGHTS,
)
from src.dataset import BrainMRIDataset, get_transforms
from src.models import NeuroSightModel


class _SyntheticEvalDataset(Dataset):
    """Lightweight synthetic dataset for offline evaluation smoke tests."""

    def __init__(self, num_samples: int = 24, img_size: int = IMG_SIZE, seed: int = SEED) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.randn(num_samples, 3, img_size, img_size, generator=generator)
        # Ensure every class appears when num_samples >= NUM_CLASSES.
        base = torch.arange(num_samples) % NUM_CLASSES
        perm = torch.randperm(num_samples, generator=generator)
        self.targets = base[perm]
        self.df = pd.DataFrame(
            {
                "image_path": [f"synthetic/sample_{i:03d}.png" for i in range(num_samples)],
                "label": self.targets.tolist(),
                "class_name": [LABELS[int(t)] for t in self.targets.tolist()],
            }
        )

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.images[idx], int(self.targets[idx].item())


def _torch_load_state_dict(ckpt_path: Path, device: torch.device) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"map_location": device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    loaded = torch.load(ckpt_path, **kwargs)
    if isinstance(loaded, dict):
        if "model_state_dict" in loaded:
            return loaded["model_state_dict"]
        if "state_dict" in loaded:
            return loaded["state_dict"]
    return loaded


def _relative_or_str(path: Path) -> str:
    try:
        return path.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def load_model(
    mode: str,
    checkpoint_path: str | Path | None = None,
    *,
    vit_name: str = "vit_small_patch16_224",
    proj_dim: int = 512,
    dropout: float = 0.3,
    device: torch.device | None = None,
    require_checkpoint: bool = True,
) -> NeuroSightModel:
    """Instantiate ``NeuroSightModel`` in eval mode and load saved weights."""
    resolved_device = device if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = NeuroSightModel(
        mode=mode,
        vit_name=vit_name,
        pretrained=False,
        proj_dim=proj_dim,
        dropout=dropout,
    ).to(resolved_device)

    ckpt_path = Path(checkpoint_path) if checkpoint_path else WEIGHTS[mode]
    if require_checkpoint:
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at {ckpt_path}. Pass --checkpoint <path> or use --smoke-test."
            )
        state_dict = _torch_load_state_dict(ckpt_path, resolved_device)
        model.load_state_dict(state_dict, strict=True)
    elif checkpoint_path is not None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}.")
        state_dict = _torch_load_state_dict(ckpt_path, resolved_device)
        model.load_state_dict(state_dict, strict=True)

    model.eval()
    return model


def run_inference(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run forward passes on ``loader`` and return ``(y_true, y_pred, y_prob)``."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images, targets = batch[0], batch[1]
            images = images.to(device, non_blocking=True)
            targets_np = (
                targets.detach().cpu().numpy().astype(np.int64)
                if isinstance(targets, torch.Tensor)
                else np.asarray(targets, dtype=np.int64)
            )

            logits = model(images)
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().astype(np.float32)
            preds = np.argmax(probs, axis=1).astype(np.int64)

            all_targets.append(targets_np)
            all_preds.append(preds)
            all_probs.append(probs)

    if not all_targets:
        raise ValueError("DataLoader yielded 0 samples.")

    return (
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_preds, axis=0),
        np.concatenate(all_probs, axis=0),
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str] | None = None,
) -> tuple[dict[str, Any], str, np.ndarray, np.ndarray]:
    """Compute accuracy, precision/recall/F1, optional OvR ROC-AUC, and confusion matrices."""
    label_indices = list(range(NUM_CLASSES))
    names = class_names if class_names is not None else [LABELS[i] for i in label_indices]

    acc = float(accuracy_score(y_true, y_pred))
    per_prec, per_rec, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, zero_division=0
    )
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="macro", zero_division=0
    )
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="weighted", zero_division=0
    )

    cm_raw = confusion_matrix(y_true, y_pred, labels=label_indices)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_raw.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_raw, dtype=np.float64),
        where=row_sums != 0,
    )

    y_prob_64 = np.asarray(y_prob, dtype=np.float64)
    prob_sums = y_prob_64.sum(axis=1, keepdims=True)
    y_prob_norm = np.divide(
        y_prob_64,
        prob_sums,
        out=np.full_like(y_prob_64, 1.0 / NUM_CLASSES),
        where=prob_sums > 0,
    )

    present_classes = np.unique(y_true)
    macro_auc: float | None = None
    if len(present_classes) == NUM_CLASSES:
        try:
            macro_auc = float(
                roc_auc_score(
                    y_true, y_prob_norm, multi_class="ovr", average="macro", labels=label_indices
                )
            )
        except ValueError:
            macro_auc = None

    per_class: dict[str, dict[str, float | int | None]] = {}
    for i, name in enumerate(names):
        y_bin = (y_true == i).astype(np.int64)
        cls_auc: float | None = None
        if 0 < int(y_bin.sum()) < len(y_bin):
            try:
                cls_auc = float(roc_auc_score(y_bin, y_prob_norm[:, i]))
            except ValueError:
                cls_auc = None
        per_class[name] = {
            "precision": round(float(per_prec[i]), 6),
            "recall": round(float(per_rec[i]), 6),
            "f1": round(float(per_f1[i]), 6),
            "support": int(per_sup[i]),
            "roc_auc_ovr": round(cls_auc, 6) if cls_auc is not None else None,
        }

    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=names,
        digits=4,
        zero_division=0,
    )

    metrics: dict[str, Any] = {
        "num_samples": int(len(y_true)),
        "class_names": names,
        "accuracy": round(acc, 6),
        "macro_precision": round(float(macro_prec), 6),
        "macro_recall": round(float(macro_rec), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_precision": round(float(weighted_prec), 6),
        "weighted_recall": round(float(weighted_rec), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "macro_roc_auc_ovr": round(macro_auc, 6) if macro_auc is not None else None,
        "per_class": per_class,
        "confusion_matrix": cm_raw.astype(int).tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 6).tolist(),
    }
    return metrics, report_text, cm_raw, cm_norm


def plot_confusion_matrix(
    cm_raw: np.ndarray,
    cm_norm: np.ndarray,
    class_names: list[str],
    save_path: str | Path,
    *,
    title: str = "Confusion Matrix",
) -> Path:
    """Save a confusion matrix heatmap showing raw counts and row percentages."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(7.2, 6.2), dpi=200)
    FigureCanvasAgg(fig)
    ax = fig.subplots(1, 1)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized recall")

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title, pad=12)

    for i in range(cm_raw.shape[0]):
        for j in range(cm_raw.shape[1]):
            count = int(cm_raw[i, j])
            pct = float(cm_norm[i, j]) * 100.0
            text_color = "white" if cm_norm[i, j] >= 0.5 else "#1a1a1a"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="medium",
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    return out_path


def _build_predictions_df(
    dataset: Any,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    df = getattr(dataset, "df", None)
    if df is not None and "image_path" in df.columns:
        image_paths = df["image_path"].iloc[: len(y_true)].astype(str).tolist()
    else:
        image_paths = [str(i) for i in range(len(y_true))]

    data: dict[str, Any] = {
        "image_path": image_paths,
        "true_label": y_true.astype(int),
        "true_class": [LABELS[int(t)] for t in y_true],
        "pred_label": y_pred.astype(int),
        "pred_class": [LABELS[int(p)] for p in y_pred],
        "correct": (y_true == y_pred),
        "confidence": np.round(y_prob.max(axis=1), 6),
    }
    for i, name in enumerate(class_names):
        data[f"prob_{name}"] = np.round(y_prob[:, i], 6)
    return pd.DataFrame(data)


def _save_outputs(
    output_dir: Path,
    metrics: dict[str, Any],
    report_text: str,
    cm_raw: np.ndarray,
    cm_norm: np.ndarray,
    preds_df: pd.DataFrame,
    *,
    title: str,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    report_path = output_dir / "classification_report.txt"
    cm_path = output_dir / "confusion_matrix.png"
    preds_path = output_dir / "predictions.csv"

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_path.write_text(report_text + "\n", encoding="utf-8")
    plot_confusion_matrix(cm_raw, cm_norm, metrics["class_names"], cm_path, title=title)
    preds_df.to_csv(preds_path, index=False)

    return {
        "metrics_json": _relative_or_str(metrics_path),
        "report_txt": _relative_or_str(report_path),
        "confusion_matrix_png": _relative_or_str(cm_path),
        "predictions_csv": _relative_or_str(preds_path),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a NeuroSightModel checkpoint and save metrics and confusion matrix artifacts."""
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    class_names = [LABELS[i] for i in range(NUM_CLASSES)]

    if args.smoke_test:
        dataset: Dataset = _SyntheticEvalDataset(
            num_samples=max(8, args.batch_size), img_size=args.img_size, seed=SEED
        )
        split_label = "synthetic_smoke_test"
        num_workers = 0
        ckpt_display = args.checkpoint if args.checkpoint else "(uninitialized smoke-test weights)"
        model = load_model(
            mode=args.mode,
            checkpoint_path=args.checkpoint or None,
            vit_name=args.vit_name,
            proj_dim=args.proj_dim,
            dropout=args.dropout,
            device=device,
            require_checkpoint=False,
        )
    else:
        csv_path = Path(args.csv) if args.csv else SPLITS_DIR / f"{args.split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Split CSV not found at {csv_path}.")
        dataset = BrainMRIDataset(
            csv_path=csv_path,
            data_dir=args.data_dir or None,
            transform=get_transforms(img_size=args.img_size, is_train=False),
        )
        split_label = _relative_or_str(csv_path)
        num_workers = args.num_workers
        ckpt_path = Path(args.checkpoint) if args.checkpoint else WEIGHTS[args.mode]
        ckpt_display = _relative_or_str(ckpt_path)
        model = load_model(
            mode=args.mode,
            checkpoint_path=ckpt_path,
            vit_name=args.vit_name,
            proj_dim=args.proj_dim,
            dropout=args.dropout,
            device=device,
            require_checkpoint=True,
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    y_true, y_pred, y_prob = run_inference(model, loader, device, max_batches=args.max_batches)
    metrics, report_text, cm_raw, cm_norm = compute_metrics(
        y_true, y_pred, y_prob, class_names=class_names
    )
    preds_df = _build_predictions_df(dataset, y_true, y_pred, y_prob, class_names)

    metrics = {
        "mode": args.mode,
        "checkpoint_path": ckpt_display,
        "split": split_label,
        "device": str(device),
        "smoke_test": args.smoke_test,
        **metrics,
    }

    title = f"NeuroSight-XAI ({args.mode.upper()}) — Acc: {metrics['accuracy'] * 100:.2f}%"
    if args.output_dir:
        saved = _save_outputs(
            Path(args.output_dir), metrics, report_text, cm_raw, cm_norm, preds_df, title=title
        )
        saved_note = ""
    elif args.smoke_test:
        with tempfile.TemporaryDirectory() as tmp_dir:
            saved = _save_outputs(
                Path(tmp_dir), metrics, report_text, cm_raw, cm_norm, preds_df, title=title
            )
        saved_note = " (temp files cleaned up; pass --output-dir to keep)"
    else:
        default_dir = _REPO_ROOT / "outputs" / "eval" / args.mode
        saved = _save_outputs(
            default_dir, metrics, report_text, cm_raw, cm_norm, preds_df, title=title
        )
        saved_note = ""

    print(
        f"[NeuroSight-XAI eval] mode={args.mode} | split={split_label} | "
        f"samples={metrics['num_samples']} | device={device} | ckpt={ckpt_display}"
    )
    print(
        f"Accuracy={metrics['accuracy']:.4f} | "
        f"Macro P/R/F1={metrics['macro_precision']:.4f}/"
        f"{metrics['macro_recall']:.4f}/{metrics['macro_f1']:.4f} | "
        f"Weighted F1={metrics['weighted_f1']:.4f}"
        + (
            f" | Macro ROC-AUC={metrics['macro_roc_auc_ovr']:.4f}"
            if metrics["macro_roc_auc_ovr"] is not None
            else ""
        )
    )
    print("\nClassification Report:")
    print(report_text)
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm_raw)
    print(
        f"\n[done] Saved metrics={saved['metrics_json']} | report={saved['report_txt']} | "
        f"confusion_matrix={saved['confusion_matrix_png']} | predictions={saved['predictions_csv']}"
        f"{saved_note}"
    )
    metrics["artifacts"] = saved
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate NeuroSight-XAI brain MRI checkpoints.")
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=("resnet", "vit", "hybrid"),
        help="Model architecture mode defined in src/models.py.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Path to checkpoint (.pth). Defaults to src.config.WEIGHTS[mode].",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=("train", "val", "test"),
        help="Dataset split CSV under data/splits/ (ignored if --csv is set).",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="",
        help="Optional explicit path to a split CSV file.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="",
        help="Root directory containing raw MRI images referenced by the split CSV.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--img-size", type=int, default=IMG_SIZE, help="Model input image size.")
    parser.add_argument("--vit-name", type=str, default="vit_small_patch16_224", help="timm ViT backbone.")
    parser.add_argument("--proj-dim", type=int, default=512, help="Shared projection dimension.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Classifier/fusion dropout rate.")
    parser.add_argument("--device", type=str, default="", help="Force 'cuda' or 'cpu' (auto by default).")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Directory to save metrics.json, classification_report.txt, confusion_matrix.png, and predictions.csv.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on batches for quick sanity checks.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run end-to-end evaluation on synthetic tensors without requiring a dataset or checkpoint.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    evaluate(args)


if __name__ == "__main__":
    main()

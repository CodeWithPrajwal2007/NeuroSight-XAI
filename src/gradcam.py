"""Grad-CAM explainability utilities for NeuroSight-XAI brain MRI classifiers.

Hooks onto the spatial CNN feature map returned by ``NeuroSightModel`` when
``return_feat_map=True`` (supported for ``mode='resnet'`` and ``mode='hybrid'``).
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running either `python -m src.gradcam` or `python src/gradcam.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from src.config import (
    IMG_SIZE,
    LABELS,
    LABEL_TO_IDX,
    NUM_CLASSES,
    WEIGHTS,
)
from src.dataset import get_transforms
from src.models import NeuroSightModel


@dataclass(frozen=True)
class GradCAMResult:
    """Output bundle for a single-image Grad-CAM explanation."""

    heatmap: np.ndarray
    predicted_class: int
    predicted_label: str
    target_class: int
    target_label: str
    confidence: float
    target_probability: float
    probabilities: dict[str, float]
    logits: np.ndarray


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


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None or device == "":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _infer_model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _parse_target_class(value: str | int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        if not (0 <= value < NUM_CLASSES):
            raise ValueError(f"target_class {value} out of range [0, {NUM_CLASSES - 1}].")
        return value
    cleaned = str(value).strip().lower()
    if not cleaned:
        return None
    if cleaned.isdigit():
        idx = int(cleaned)
        if not (0 <= idx < NUM_CLASSES):
            raise ValueError(f"target_class {idx} out of range [0, {NUM_CLASSES - 1}].")
        return idx
    if cleaned in LABEL_TO_IDX:
        return LABEL_TO_IDX[cleaned]
    raise ValueError(
        f"Unknown target class '{value}'. Expected 0..{NUM_CLASSES - 1} or one of {list(LABEL_TO_IDX.keys())}."
    )


def load_model_for_gradcam(
    mode: str = "hybrid",
    checkpoint_path: str | Path | None = None,
    *,
    vit_name: str = "vit_small_patch16_224",
    proj_dim: int = 512,
    dropout: float = 0.3,
    device: str | torch.device | None = None,
    require_checkpoint: bool = True,
) -> NeuroSightModel:
    """Instantiate ``NeuroSightModel`` in eval mode and optionally load a checkpoint."""
    if mode not in {"resnet", "hybrid"}:
        raise ValueError(
            f"Grad-CAM requires a CNN spatial feature map and supports mode 'resnet' or 'hybrid', got '{mode}'."
        )

    resolved_device = _resolve_device(device)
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


def preprocess_image(
    image: str | Path | Image.Image,
    img_size: int = IMG_SIZE,
) -> tuple[np.ndarray, torch.Tensor]:
    """Load an MRI image and return ``(original_rgb_uint8, input_tensor_[1,3,H,W])``."""
    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        img_path = Path(image)
        if not img_path.exists():
            raise FileNotFoundError(f"Image file not found: {img_path}")
        with Image.open(img_path) as opened:
            pil_img = opened.convert("RGB")

    orig_rgb = np.array(pil_img, dtype=np.uint8)
    transform = get_transforms(img_size=img_size, is_train=False)
    tensor = transform(pil_img).unsqueeze(0)
    return orig_rgb, tensor


def _prepare_input_tensor(input_tensor: torch.Tensor) -> torch.Tensor:
    if input_tensor.ndim == 3:
        return input_tensor.unsqueeze(0)
    if input_tensor.ndim == 4:
        if input_tensor.shape[0] != 1:
            raise ValueError(
                f"GradCAM expects a single image batch (B=1), got shape {tuple(input_tensor.shape)}."
            )
        return input_tensor
    raise ValueError(
        f"Expected input tensor of shape [3, H, W] or [1, 3, H, W], got {tuple(input_tensor.shape)}."
    )


def _to_rgb_uint8(image: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"), dtype=np.uint8)

    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported image shape for overlay: {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, 0.0, 1.0) * 255.0 if arr.max() <= 1.0 else np.clip(arr, 0.0, 255.0)
        return np.round(arr).astype(np.uint8)
    return arr.astype(np.uint8)


class GradCAM:
    """Grad-CAM generator hooked onto the feature map returned by ``model(x, return_feat_map=True)``."""

    def __init__(self, model: nn.Module, device: str | torch.device | None = None) -> None:
        if getattr(model, "mode", None) == "vit":
            raise ValueError(
                "Grad-CAM requires a CNN spatial feature map, which is unavailable for mode='vit'. "
                "Use mode='resnet' or mode='hybrid'."
            )
        self.model = model
        self.device = _resolve_device(device) if device is not None else _infer_model_device(model)

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: int | str | None = None,
        out_size: tuple[int, int] | None = None,
    ) -> GradCAMResult:
        """Compute a normalized Grad-CAM heatmap and prediction metadata for one image.

        Args:
            input_tensor: Preprocessed MRI tensor of shape ``[3, H, W]`` or ``[1, 3, H, W]``.
            target_class: Class index or label name to explain. Defaults to the predicted class.
            out_size: Optional ``(height, width)`` for the returned heatmap. Defaults to input HxW.
        """
        batch = _prepare_input_tensor(input_tensor)
        parsed_target = _parse_target_class(target_class)

        if out_size is not None:
            if len(out_size) != 2 or out_size[0] <= 0 or out_size[1] <= 0:
                raise ValueError(f"out_size must be positive (height, width), got {out_size}.")
            target_size = (int(out_size[0]), int(out_size[1]))
        else:
            target_size = (int(batch.shape[-2]), int(batch.shape[-1]))

        was_training = self.model.training
        self.model.eval()

        captured_grads: list[torch.Tensor] = []

        def _capture_grad(grad: torch.Tensor) -> None:
            captured_grads.append(grad.detach())

        hook_handle = None
        inf_ctx: contextlib.AbstractContextManager[Any] = (
            torch.inference_mode(False)
            if hasattr(torch, "is_inference_mode_enabled") and torch.is_inference_mode_enabled()
            else contextlib.nullcontext()
        )

        try:
            with inf_ctx, torch.enable_grad():
                x = batch.to(self.device).detach().clone()
                x.requires_grad_(True)

                output = self.model(x, return_feat_map=True)
                if not isinstance(output, (tuple, list)) or len(output) != 2:
                    raise ValueError(
                        "Model must return (logits, fmap) when called with return_feat_map=True."
                    )
                logits, fmap = output

                if fmap is None:
                    raise ValueError(
                        "Model returned fmap=None for return_feat_map=True. "
                        "Grad-CAM requires a CNN spatial feature map (mode='resnet' or mode='hybrid')."
                    )
                if fmap.ndim != 4:
                    raise ValueError(
                        f"Expected 4D feature map [B, C, H, W], got shape {tuple(fmap.shape)}."
                    )
                if logits.ndim != 2 or logits.shape[0] != 1:
                    raise ValueError(
                        f"Expected logits of shape [1, num_classes], got {tuple(logits.shape)}."
                    )
                if not fmap.requires_grad:
                    raise RuntimeError(
                        "Returned feature map does not require gradients; ensure the forward pass "
                        "is not wrapped in torch.no_grad() or frozen without input gradients."
                    )

                hook_handle = fmap.register_hook(_capture_grad)

                logits_1d = logits[0]
                probs_tensor = torch.softmax(logits_1d.detach(), dim=-1)
                pred_idx = int(torch.argmax(probs_tensor).item())
                cls_idx = pred_idx if parsed_target is None else parsed_target
                if not (0 <= cls_idx < logits_1d.shape[0]):
                    raise ValueError(
                        f"target_class {cls_idx} out of range for {logits_1d.shape[0]} classes."
                    )

                score = logits_1d[cls_idx]
                self.model.zero_grad(set_to_none=True)
                score.backward()

                if not captured_grads:
                    raise RuntimeError("Grad-CAM backward hook on fmap did not capture gradients.")

                grads = captured_grads[0]  # [1, C, h, w]
                weights = grads.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
                cam = (weights * fmap.detach()).sum(dim=1, keepdim=True)  # [1, 1, h, w]
                cam = F.relu(cam)
                cam = F.interpolate(
                    cam,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
                cam_np = cam.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
                logits_np = logits_1d.detach().cpu().numpy().astype(np.float32)
                probs_np = probs_tensor.cpu().numpy().astype(np.float32)
        finally:
            if hook_handle is not None:
                hook_handle.remove()
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)

        if not np.isfinite(cam_np).all():
            raise RuntimeError("Non-finite values encountered while computing Grad-CAM heatmap.")

        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)
        cam_np = np.clip(cam_np, 0.0, 1.0).astype(np.float32)

        probabilities = {
            LABELS.get(i, str(i)): float(probs_np[i]) for i in range(len(probs_np))
        }
        return GradCAMResult(
            heatmap=cam_np,
            predicted_class=pred_idx,
            predicted_label=LABELS.get(pred_idx, str(pred_idx)),
            target_class=cls_idx,
            target_label=LABELS.get(cls_idx, str(cls_idx)),
            confidence=float(probs_np[pred_idx]),
            target_probability=float(probs_np[cls_idx]),
            probabilities=probabilities,
            logits=logits_np,
        )

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | str | None = None,
        out_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Return only the normalized float32 ``[H, W]`` Grad-CAM heatmap."""
        return self.explain(input_tensor, target_class=target_class, out_size=out_size).heatmap

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: int | str | None = None,
        out_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        return self.generate(input_tensor, target_class=target_class, out_size=out_size)


def overlay_heatmap(
    image: np.ndarray | Image.Image,
    heatmap: np.ndarray,
    *,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a normalized ``[H, W]`` Grad-CAM heatmap onto an RGB MRI image.

    Returns an RGB ``uint8`` NumPy array of shape ``(H, W, 3)``.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")

    base_rgb = _to_rgb_uint8(image)
    img_h, img_w = base_rgb.shape[:2]

    cam = np.asarray(heatmap, dtype=np.float32)
    if cam.ndim != 2:
        raise ValueError(f"Expected 2D heatmap [H, W], got shape {cam.shape}.")
    if cam.shape != (img_h, img_w):
        cam = cv2.resize(cam, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    cam_uint8 = np.round(np.clip(cam, 0.0, 1.0) * 255.0).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)


def save_gradcam_figure(
    image: np.ndarray | Image.Image,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    save_path: str | Path,
    *,
    title: str | None = None,
    result: GradCAMResult | None = None,
    true_label: str | None = None,
) -> Path:
    """Save a 3-panel (Original MRI | Grad-CAM Heatmap | Overlay) PNG figure."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_rgb = _to_rgb_uint8(image)

    cam = np.asarray(heatmap, dtype=np.float32)
    img_h, img_w = base_rgb.shape[:2]
    if cam.shape != (img_h, img_w):
        cam = cv2.resize(cam, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    fig = Figure(figsize=(12, 4.2), dpi=180)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    axes[0].imshow(base_rgb)
    axes[0].set_title("Original MRI" + (f" (True: {true_label})" if true_label else ""))
    axes[0].axis("off")

    im = axes[1].imshow(np.clip(cam, 0.0, 1.0), cmap="jet", vmin=0.0, vmax=1.0)
    heatmap_title = "Grad-CAM Heatmap"
    if result is not None:
        heatmap_title = f"Grad-CAM (target: {result.target_label})"
    axes[1].set_title(heatmap_title)
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    overlay_title = "Overlay"
    if result is not None:
        overlay_title = f"Pred: {result.predicted_label} ({result.confidence * 100:.1f}%)"
    axes[2].set_title(overlay_title)
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=11, y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    return out_path


def _make_synthetic_mri(img_size: int = IMG_SIZE) -> Image.Image:
    """Build a synthetic brain-like grayscale RGB image for offline smoke tests."""
    yy, xx = np.mgrid[0:img_size, 0:img_size]
    cy, cx = img_size / 2.0, img_size / 2.0
    brain_mask = ((yy - cy) / (img_size * 0.36)) ** 2 + ((xx - cx) / (img_size * 0.30)) ** 2 <= 1.0
    canvas = np.zeros((img_size, img_size), dtype=np.float32)
    canvas[brain_mask] = 0.45
    lesion = ((yy - img_size * 0.42) ** 2 + (xx - img_size * 0.58) ** 2) <= (img_size * 0.08) ** 2
    canvas[lesion] = 0.92
    img_uint8 = np.round(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([img_uint8, img_uint8, img_uint8], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def _select_stratified_rows(df: pd.DataFrame, num_samples: int) -> pd.DataFrame:
    if num_samples <= 0 or df.empty:
        return df.iloc[0:0]
    selected_indices: list[Any] = []
    if "label" in df.columns:
        per_class = {
            cls_idx: df[df["label"] == cls_idx].index.tolist()
            for cls_idx in sorted(LABELS.keys())
        }
        offset = 0
        while len(selected_indices) < min(num_samples, len(df)):
            added_any = False
            for cls_idx in sorted(per_class.keys()):
                idxs = per_class[cls_idx]
                if offset < len(idxs):
                    selected_indices.append(idxs[offset])
                    added_any = True
                    if len(selected_indices) >= num_samples:
                        break
            if not added_any:
                break
            offset += 1
        return df.loc[selected_indices]
    return df.head(num_samples)


def _run_smoke_test(args: argparse.Namespace) -> None:
    model = load_model_for_gradcam(
        mode=args.mode,
        checkpoint_path=args.checkpoint or None,
        vit_name=args.vit_name,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
        device=args.device or None,
        require_checkpoint=False,
    )
    cam = GradCAM(model)
    sample_img = _make_synthetic_mri(args.img_size)
    orig_rgb, input_tensor = preprocess_image(sample_img, img_size=args.img_size)
    target_cls = _parse_target_class(args.target_class)

    result = cam.explain(input_tensor, target_class=target_cls, out_size=orig_rgb.shape[:2])
    if result.heatmap.shape != orig_rgb.shape[:2]:
        raise RuntimeError(
            f"Heatmap shape {result.heatmap.shape} != image shape {orig_rgb.shape[:2]}."
        )
    if not (0.0 <= float(result.heatmap.min()) and float(result.heatmap.max()) <= 1.0):
        raise RuntimeError("Heatmap values escaped [0, 1].")

    overlay = overlay_heatmap(orig_rgb, result.heatmap, alpha=args.alpha)
    if overlay.shape != orig_rgb.shape or overlay.dtype != np.uint8:
        raise RuntimeError(f"Unexpected overlay shape/dtype: {overlay.shape}, {overlay.dtype}.")

    if args.output:
        out_path = Path(args.output)
        save_gradcam_figure(
            orig_rgb,
            result.heatmap,
            overlay,
            out_path,
            title=f"NeuroSight-XAI Grad-CAM Smoke Test ({args.mode})",
            result=result,
        )
        saved_msg = f"saved={out_path}"
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / f"smoke_gradcam_{args.mode}.png"
            save_gradcam_figure(
                orig_rgb,
                result.heatmap,
                overlay,
                out_path,
                title=f"NeuroSight-XAI Grad-CAM Smoke Test ({args.mode})",
                result=result,
            )
        saved_msg = "saved=(temp file cleaned up; pass --output to keep)"

    print(
        f"[smoke-test ok] mode={args.mode} | pred={result.predicted_label} "
        f"({result.confidence:.4f}) | target={result.target_label} | "
        f"heatmap_shape={result.heatmap.shape} min={result.heatmap.min():.4f} "
        f"max={result.heatmap.max():.4f} mean={result.heatmap.mean():.4f} | {saved_msg}"
    )


def _run_batch_csv(args: argparse.Namespace, model: NeuroSightModel) -> None:
    csv_path = Path(args.split_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    chosen = _select_stratified_rows(df, args.num_samples)
    if chosen.empty:
        raise ValueError(f"No rows selected from {csv_path}.")

    data_root = Path(args.data_dir) if args.data_dir else _REPO_ROOT
    output_dir = Path(args.output_dir) if args.output_dir else _REPO_ROOT / "outputs" / "gradcam" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)

    cam = GradCAM(model)
    target_cls = _parse_target_class(args.target_class)

    for idx, (_, row) in enumerate(chosen.iterrows(), start=1):
        rel_path = Path(row["image_path"])
        img_path = rel_path if rel_path.is_absolute() else data_root / rel_path
        true_name = (
            str(row["class_name"])
            if "class_name" in row
            else LABELS.get(int(row["label"]), str(row["label"]))
            if "label" in row
            else None
        )
        orig_rgb, input_tensor = preprocess_image(img_path, img_size=args.img_size)
        result = cam.explain(input_tensor, target_class=target_cls, out_size=orig_rgb.shape[:2])
        overlay = overlay_heatmap(orig_rgb, result.heatmap, alpha=args.alpha)

        stem = f"{idx:02d}_{true_name or 'sample'}_{img_path.stem}"
        fig_path = output_dir / f"{stem}_gradcam.png"
        save_gradcam_figure(
            orig_rgb,
            result.heatmap,
            overlay,
            fig_path,
            title=f"{args.mode.upper()} | {img_path.name}",
            result=result,
            true_label=true_name,
        )
        if args.save_raw_heatmap:
            np.save(output_dir / f"{stem}_heatmap.npy", result.heatmap)
        print(
            f"[{idx:02d}/{len(chosen):02d}] {img_path.name} | true={true_name} | "
            f"pred={result.predicted_label} ({result.confidence * 100:.1f}%) -> {fig_path}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM heatmaps for NeuroSight-XAI.")
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=("resnet", "hybrid"),
        help="Model architecture mode with a CNN feature map ('resnet' or 'hybrid').",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Path to model checkpoint (.pth). Defaults to src.config.WEIGHTS[mode].",
    )
    parser.add_argument(
        "--image",
        type=str,
        default="",
        help="Path to a single MRI image file.",
    )
    parser.add_argument(
        "--split-csv",
        type=str,
        default="",
        help="Optional split CSV (e.g. data/splits/test.csv) to render multiple Grad-CAM figures.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="",
        help="Root directory containing raw MRI images referenced by --split-csv.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=4,
        help="Number of stratified samples to render when using --split-csv.",
    )
    parser.add_argument(
        "--target-class",
        type=str,
        default=None,
        help="Target class index (0-3) or name (glioma, meningioma, pituitary, notumor). Defaults to predicted class.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="Heatmap overlay blending factor in [0, 1].",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output PNG path for single-image mode or smoke test.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Output directory for --split-csv batch mode.",
    )
    parser.add_argument(
        "--save-raw-heatmap",
        action="store_true",
        help="Also save the normalized float32 heatmap array as a .npy file.",
    )
    parser.add_argument("--img-size", type=int, default=IMG_SIZE, help="Model input image size.")
    parser.add_argument("--vit-name", type=str, default="vit_small_patch16_224", help="timm ViT backbone.")
    parser.add_argument("--proj-dim", type=int, default=512, help="Shared projection dimension.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Classifier/fusion dropout rate.")
    parser.add_argument("--device", type=str, default="", help="Force 'cuda' or 'cpu' (auto by default).")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Verify Grad-CAM end-to-end on a synthetic MRI image without requiring a checkpoint.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.smoke_test:
        _run_smoke_test(args)
        return

    if not args.image and not args.split_csv:
        raise SystemExit("Provide --image <path>, --split-csv <path>, or --smoke-test.")
    if args.image and args.split_csv:
        raise SystemExit("Specify either --image or --split-csv, not both.")

    model = load_model_for_gradcam(
        mode=args.mode,
        checkpoint_path=args.checkpoint or None,
        vit_name=args.vit_name,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
        device=args.device or None,
        require_checkpoint=True,
    )

    if args.split_csv:
        _run_batch_csv(args, model)
        return

    cam = GradCAM(model)
    orig_rgb, input_tensor = preprocess_image(args.image, img_size=args.img_size)
    target_cls = _parse_target_class(args.target_class)
    result = cam.explain(input_tensor, target_class=target_cls, out_size=orig_rgb.shape[:2])
    overlay = overlay_heatmap(orig_rgb, result.heatmap, alpha=args.alpha)

    img_path = Path(args.image)
    out_path = (
        Path(args.output)
        if args.output
        else _REPO_ROOT / "outputs" / "gradcam" / args.mode / f"{img_path.stem}_gradcam.png"
    )
    save_gradcam_figure(
        orig_rgb,
        result.heatmap,
        overlay,
        out_path,
        title=f"NeuroSight-XAI ({args.mode.upper()}) | {img_path.name}",
        result=result,
    )
    if args.save_raw_heatmap:
        npy_path = out_path.with_suffix(".npy")
        np.save(npy_path, result.heatmap)
        print(f"Saved raw heatmap -> {npy_path}")

    print(
        f"[done] mode={args.mode} | image={img_path} | "
        f"pred={result.predicted_label} ({result.confidence * 100:.2f}%) | "
        f"target={result.target_label} ({result.target_probability * 100:.2f}%) | "
        f"saved={out_path}"
    )


if __name__ == "__main__":
    main()

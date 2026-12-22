"""Training and inference loops shared by the CLI commands."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .metrics import compute_metrics
from .utils import count_parameters


_AMP_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_amp_dtype(name: str = "float16") -> torch.dtype:
    key = str(name or "float16")
    if key not in _AMP_DTYPES:
        raise ValueError(f"unsupported amp_dtype {name!r}; expected one of {tuple(_AMP_DTYPES)}")
    return _AMP_DTYPES[key]


def make_grad_scaler(use_amp: bool, amp_dtype: str = "float16"):
    """GradScaler compatible with PyTorch 2.0-2.x (skipped for bfloat16)."""
    if not use_amp or str(amp_dtype) == "bfloat16":
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def _autocast(device: torch.device, enabled: bool, amp_dtype: str = "float16"):
    dtype = resolve_amp_dtype(amp_dtype) if enabled else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: str = "float16",
    scaler: Optional[Any] = None,
    grad_clip: Optional[float] = None,
    max_steps: int = 0,
    log_every: int = 0,
    epoch: int = 0,
) -> Dict[str, Any]:
    """Run one training epoch. Returns mean loss and sample/step counts."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    steps = 0
    started = time.time()

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with _autocast(device, use_amp, amp_dtype):
            logits = model(images)
            loss = criterion(logits, targets)

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()

        batch_size = int(images.size(0))
        total_loss += float(loss.detach().item()) * batch_size
        total_samples += batch_size
        steps += 1

        if log_every and steps % int(log_every) == 0:
            elapsed = time.time() - started
            print(
                f"  epoch {epoch:02d} step {steps} | loss {total_loss / total_samples:.4f} | "
                f"{total_samples / max(elapsed, 1e-9):.1f} slices/s",
                flush=True,
            )
        if max_steps and steps >= int(max_steps):
            break

    return {
        "loss": total_loss / max(total_samples, 1),
        "n_samples": total_samples,
        "steps": steps,
        "seconds": time.time() - started,
    }


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: str = "float16",
    tta: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true, y_prob)`` arrays of shape ``[N, 6]`` for a DataLoader."""
    model.eval()
    all_targets = []
    all_probs = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with _autocast(device, use_amp, amp_dtype):
            logits = model(images).float()
            if tta:
                flipped = model(torch.flip(images, dims=[-1])).float()
                logits = 0.5 * (logits + flipped)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(targets.numpy())
    if not all_probs:
        return np.zeros((0, 6), dtype=np.float32), np.zeros((0, 6), dtype=np.float32)
    return (
        np.concatenate(all_targets, axis=0).astype(np.float32),
        np.concatenate(all_probs, axis=0).astype(np.float32),
    )


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: str = "float16",
    tta: bool = False,
    any_weight: float = 2.0,
) -> Dict[str, Any]:
    """Predict a validation loader and compute the metric dict."""
    y_true, y_prob = predict_loader(model, loader, device, use_amp=use_amp, amp_dtype=amp_dtype, tta=tta)
    return compute_metrics(y_true, y_prob, any_weight=any_weight)


def describe_model(model: nn.Module) -> str:
    total = count_parameters(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"parameters {total / 1e6:.2f}M (trainable {trainable / 1e6:.2f}M)"

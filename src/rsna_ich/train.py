"""Train the ResNet-50 multi-label classifier with a strict patient-level validation split."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from .config import load_config
from .dataset import make_dataloader
from .engine import describe_model, evaluate_loader, make_grad_scaler, train_one_epoch
from .labels import LABELS, NUM_LABELS, SUBTYPES
from .metrics import format_metrics_line, format_report_markdown
from .model import build_model
from .splits import check_no_leakage
from .utils import (
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    save_json,
    save_yaml,
    seed_everything,
)

HELP = "Train ResNet-50 on a manifest split"

# +1 = higher is better, -1 = lower is better
MONITOR_DIRECTION = {
    "log_loss_weighted": -1,
    "log_loss_any": -1,
    "log_loss_mean": -1,
    "auc_any": 1,
    "auc_macro_subtypes": 1,
}


def monitor_score(metrics: Dict[str, Any], name: str) -> float:
    """Score where lower is always better (for early stopping and best-checkpoint choice)."""
    value = metrics.get(name)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("inf")
    return -float(MONITOR_DIRECTION[name]) * float(value)


def lr_factor(epoch_index: int, total_epochs: int, warmup_epochs: float) -> float:
    """Linear warm-up followed by cosine decay, as a multiplier of the base learning rate."""
    warmup = float(warmup_epochs)
    if warmup > 0 and epoch_index < warmup:
        return float(epoch_index + 1) / (warmup + 1.0)
    span = max(float(total_epochs) - warmup, 1e-9)
    progress = min(max((float(epoch_index) - warmup) / span, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _history_row(epoch_index: int, lr: float, train_loss: float, seconds: float, improved: bool, metrics: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "epoch": epoch_index,
        "lr": lr,
        "train_loss": train_loss,
        "epoch_seconds": round(seconds, 2),
        "is_best": improved,
        "val_log_loss_weighted": metrics["log_loss_weighted"],
        "val_log_loss_any": metrics["log_loss_any"],
        "val_log_loss_mean": metrics["log_loss_mean"],
        "val_auc_any": metrics["auc_any"],
        "val_auc_macro_subtypes": metrics["auc_macro_subtypes"],
    }
    for subtype in SUBTYPES:
        row[f"val_log_loss_{subtype}"] = metrics["log_loss"][subtype]
        row[f"val_auc_{subtype}"] = metrics["roc_auc"][subtype]
    return row


def add_args(parser) -> None:
    parser.add_argument("--config", default=None, help="YAML config (default: built-in defaults = configs/resnet50.yaml)")
    parser.add_argument("--train-csv", default="data/splits/train.csv", help="Training split CSV")
    parser.add_argument("--val-csv", default="data/splits/val.csv", help="Validation split CSV")
    parser.add_argument("--image-root", default=None, help="DICOM root folder (default: data.image_root in config)")
    parser.add_argument("--out-dir", default="runs/resnet50", help="Folder for checkpoints, history and reports")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None, help="DataLoader worker processes")
    parser.add_argument("--device", default="auto", help="auto | cuda | cuda:0 | mps | cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true", help="Random init instead of ImageNet weights")
    parser.add_argument("--max-steps", type=int, default=None, help="Limit optimizer steps per epoch (debugging)")
    parser.add_argument("--resume", default=None, help="Checkpoint (e.g. last.pt) to resume from")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="Override any config value")


def run(args) -> None:
    cfg = load_config(args.config, args.overrides)
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        cfg["train"]["lr"] = float(args.lr)
    if args.image_size is not None:
        cfg["data"]["image_size"] = int(args.image_size)
    if args.workers is not None:
        cfg["data"]["num_workers"] = int(args.workers)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = int(args.max_steps)
    # Re-validate after CLI edits.
    from .config import validate_config

    validate_config(cfg)

    seed = int(cfg["seed"])
    seed_everything(seed)
    device = resolve_device(args.device)
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    eval_cfg = cfg["eval"]

    train_csv = Path(args.train_csv)
    val_csv = Path(args.val_csv)
    image_root = Path(args.image_root or data_cfg["image_root"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(out_dir / "config.yaml", cfg)

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    for name, frame in (("train", train_df), ("val", val_df)):
        missing = [c for c in ["path", *LABELS] if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} CSV is missing columns {missing}")
        if len(frame) == 0:
            raise ValueError(f"{name} CSV is empty")
    # Hard guarantee: no patient (nor study/series/slice) is shared by both splits.
    check_no_leakage(train_df, val_df, group_col="patient_id")

    pin_memory = device.type == "cuda"
    batch_size = int(train_cfg["batch_size"])
    workers = int(data_cfg["num_workers"])
    train_loader = make_dataloader(
        train_df,
        image_root,
        data_cfg,
        train=True,
        batch_size=batch_size,
        num_workers=workers,
        shuffle=True,
        drop_last=len(train_df) >= batch_size,
        pin_memory=pin_memory,
    )
    val_loader = make_dataloader(
        val_df,
        image_root,
        data_cfg,
        train=False,
        batch_size=int(train_cfg["eval_batch_size"]),
        num_workers=workers,
        shuffle=False,
        pin_memory=pin_memory,
    )

    model = build_model(
        arch=cfg["model"]["arch"],
        num_classes=NUM_LABELS,
        pretrained=bool(cfg["model"]["pretrained"]),
        dropout=float(cfg["model"]["dropout"]),
    ).to(device)

    pos_weight = train_cfg.get("pos_weight")
    weight_tensor: Optional[torch.Tensor] = None
    if pos_weight is not None:
        weight_tensor = torch.tensor(pos_weight, dtype=torch.float32, device=device)
        if str(train_cfg["monitor"]).startswith("log_loss"):
            print(
                "Warning: train.pos_weight shifts predicted probabilities upward and typically "
                "worsens log loss unless probabilities are calibrated post-hoc."
            )
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    total_epochs = int(train_cfg["epochs"])
    warmup_epochs = float(train_cfg["warmup_epochs"])
    scheduler = LambdaLR(optimizer, lr_lambda=lambda e: lr_factor(e, total_epochs, warmup_epochs))

    amp_dtype = str(train_cfg.get("amp_dtype", "float16"))
    use_amp = bool(train_cfg["amp"]) and device.type == "cuda"
    if use_amp and amp_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        print("Warning: CUDA device does not report bfloat16 support; falling back to float16 AMP.")
        amp_dtype = "float16"
    if device.type == "cuda" and bool(train_cfg.get("cudnn_benchmark", False)):
        torch.backends.cudnn.benchmark = True
    scaler = make_grad_scaler(use_amp, amp_dtype=amp_dtype)

    monitor = train_cfg["monitor"]
    patience = int(train_cfg["patience"])
    grad_clip = float(train_cfg["grad_clip"]) or None
    max_steps = int(train_cfg.get("max_steps") or 0)
    log_every = int(train_cfg.get("log_every") or 0)

    start_epoch = 0
    best_score = float("inf")
    best_epoch: Optional[int] = None
    best_metrics: Optional[Dict[str, Any]] = None
    bad_epochs = 0
    history: List[Dict[str, Any]] = []

    if args.resume:
        ckpt = load_checkpoint(Path(args.resume))
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        else:
            for _ in range(start_epoch):
                scheduler.step()
        if scaler is not None and "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("monitor") == monitor:
            if ckpt.get("best_score") is not None:
                best_score = float(ckpt["best_score"])
            if ckpt.get("best_epoch") is not None:
                best_epoch = int(ckpt["best_epoch"])
            if ckpt.get("best_metrics") is not None:
                best_metrics = ckpt["best_metrics"]
            if ckpt.get("bad_epochs") is not None:
                bad_epochs = int(ckpt["bad_epochs"])
        history_path = out_dir / "history.csv"
        if history_path.is_file():
            prior = pd.read_csv(history_path)
            if "epoch" in prior.columns:
                prior = prior[prior["epoch"] <= start_epoch]
            history = prior.to_dict(orient="records")
        print(
            f"Resumed from {args.resume} (completed epoch {start_epoch}, "
            f"best epoch {best_epoch}, bad epochs {bad_epochs})"
        )

    print(
        f"Device: {device} | ResNet-50, {describe_model(model)} | "
        f"AMP: {use_amp}" + (f" ({amp_dtype})" if use_amp else "")
    )
    print(f"Train: {len(train_df)} slices / {train_df['patient_id'].nunique()} patients ({len(train_loader)} batches of {batch_size})")
    print(f"Val:   {len(val_df)} slices / {val_df['patient_id'].nunique()} patients | patient-level split verified (no overlap)")
    print(f"Epochs: {start_epoch + 1}..{total_epochs} | lr {train_cfg['lr']} | image size {data_cfg['image_size']} | monitor: {monitor}")

    for epoch in range(start_epoch, total_epochs):
        epoch_started = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
            grad_clip=grad_clip,
            max_steps=max_steps,
            log_every=log_every,
            epoch=epoch + 1,
        )
        val_metrics = evaluate_loader(
            model,
            val_loader,
            device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            tta=bool(eval_cfg["tta"]),
            any_weight=float(eval_cfg["any_weight"]),
        )
        scheduler.step()

        score = monitor_score(val_metrics, monitor)
        improved = score < best_score
        if improved:
            best_score = score
            best_epoch = epoch + 1
            best_metrics = val_metrics
            bad_epochs = 0
        else:
            bad_epochs += 1

        elapsed = time.time() - epoch_started
        history.append(_history_row(epoch + 1, current_lr, train_stats["loss"], elapsed, improved, val_metrics))
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

        state: Dict[str, Any] = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "arch": cfg["model"]["arch"],
            "labels": list(LABELS),
            "config": cfg,
            "epoch": epoch + 1,
            "monitor": monitor,
            "monitor_score": score,
            "best_score": best_score,
            "best_metrics": best_metrics,
            "bad_epochs": bad_epochs,
            "val_metrics": val_metrics,
            "best_epoch": best_epoch,
            "seed": seed,
        }
        save_checkpoint(state, out_dir / "last.pt")
        if improved:
            save_checkpoint(state, out_dir / "best.pt")

        marker = " | best" if improved else ""
        print(
            f"Epoch {epoch + 1:02d}/{total_epochs} | lr {current_lr:.2e} | train loss {train_stats['loss']:.4f} | "
            f"{format_metrics_line(val_metrics)} | {elapsed:.1f}s{marker}",
            flush=True,
        )

        if patience > 0 and bad_epochs >= patience:
            print(f"Early stopping: no improvement in {patience} epoch(s). Best epoch: {best_epoch}")
            break

    if best_metrics is None:  # training loop did not run and checkpoint had no best_metrics
        best_metrics = val_metrics if "val_metrics" in locals() else None
        if best_metrics is None:
            raise RuntimeError("No epoch was trained; increase --epochs or remove --resume")

    save_json(
        out_dir / "val_metrics.json",
        {"best_epoch": best_epoch, "monitor": monitor, "metrics": best_metrics},
    )
    (out_dir / "report.md").write_text(
        format_report_markdown(
            best_metrics,
            title=f"Validation report - best checkpoint (epoch {best_epoch})",
            n_patients=int(val_df["patient_id"].nunique()),
        ),
        encoding="utf-8",
    )
    best_value = best_metrics.get(monitor)
    print(f"Done. Best epoch {best_epoch} | {monitor} = {best_value:.4f}" if isinstance(best_value, (int, float)) else f"Done. Best epoch {best_epoch}")
    print(f"Checkpoints: {out_dir / 'best.pt'}, {out_dir / 'last.pt'}")
    print(f"Report: {out_dir / 'report.md'}")
    print(
        f"Next: python -m rsna_ich evaluate --checkpoint {out_dir / 'best.pt'} "
        f"--csv {val_csv} --image-root {image_root} --out-dir {out_dir / 'eval'}"
    )

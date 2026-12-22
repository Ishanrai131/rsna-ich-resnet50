"""Evaluate a trained checkpoint: log loss, per-subtype ROC-AUC and patient-level bootstrap CIs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from .dataset import make_dataloader
from .engine import predict_loader
from .labels import LABELS, NUM_LABELS
from .metrics import bootstrap_ci, compute_metrics, enforce_any_consistency, format_report_markdown
from .model import build_model
from .utils import load_checkpoint, resolve_device, save_json

HELP = "Evaluate a checkpoint on a labelled patient-level split"


def add_args(parser) -> None:
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt / last.pt")
    parser.add_argument("--csv", required=True, help="Labelled CSV (e.g. data/splits/val.csv) with path + labels + patient_id")
    parser.add_argument("--image-root", default=None, help="DICOM root folder (default: data.image_root stored in the checkpoint)")
    parser.add_argument("--out-dir", default=None, help="Output folder (default: <checkpoint folder>/eval)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap", type=int, default=None, help="Bootstrap resamples (default: eval.bootstrap_reps; 0 disables)")
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Average predictions with the horizontally flipped image (use --no-tta to override checkpoint config)",
    )
    parser.add_argument(
        "--enforce-any",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enforce prob_any >= max(prob_subtypes) (use --no-enforce-any to override checkpoint config)",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="Evaluate only the first N rows (debugging)")
    parser.add_argument("--no-save-predictions", action="store_true", help="Do not write predictions.csv")


def evaluate_checkpoint(
    checkpoint: Path,
    csv_path: Path,
    image_root=None,
    out_dir=None,
    batch_size=None,
    workers=None,
    device_name="auto",
    bootstrap_reps=None,
    tta=None,
    enforce_any=None,
    max_samples=0,
    save_predictions=True,
    verbose=True,
) -> Dict[str, Any]:
    """Evaluate ``checkpoint`` on ``csv_path`` and write metrics.json / report.md / predictions.csv."""
    ckpt = load_checkpoint(checkpoint)
    cfg = ckpt["config"]
    data_cfg = dict(cfg["data"])
    eval_cfg = dict(cfg.get("eval", {}))
    device = resolve_device(device_name)

    df = pd.read_csv(csv_path)
    missing = [c for c in ["path", *LABELS] if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns {missing}")
    if max_samples and int(max_samples) > 0:
        df = df.iloc[: int(max_samples)].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"{csv_path} has no rows to evaluate")

    root = image_root if image_root is not None else data_cfg.get("image_root")
    batch_size = int(batch_size or eval_cfg.get("batch_size", 128))
    workers = int(workers if workers is not None else data_cfg.get("num_workers", 0))
    loader = make_dataloader(
        df,
        root,
        data_cfg,
        train=False,
        batch_size=batch_size,
        num_workers=workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    model_dropout = float(cfg.get("model", {}).get("dropout", 0.0))
    model = build_model(
        arch=ckpt.get("arch", "resnet50"),
        num_classes=NUM_LABELS,
        pretrained=False,
        dropout=model_dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    amp_dtype = str(cfg["train"].get("amp_dtype", "float16"))
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    use_tta = bool(eval_cfg.get("tta", False)) if tta is None else bool(tta)
    use_enforce_any = bool(eval_cfg.get("enforce_any", False)) if enforce_any is None else bool(enforce_any)
    y_true, y_prob = predict_loader(model, loader, device, use_amp=use_amp, amp_dtype=amp_dtype, tta=use_tta)
    if use_enforce_any:
        y_prob = enforce_any_consistency(y_prob)

    any_weight = float(eval_cfg.get("any_weight", 2.0))
    metrics = compute_metrics(y_true, y_prob, any_weight=any_weight)

    if "patient_id" in df.columns:
        group_col = "patient_id"
    elif "study_instance_uid" in df.columns:
        group_col = "study_instance_uid"
    else:
        group_col = None
    n_patients = int(df[group_col].nunique()) if group_col else None
    metrics["n_patients"] = n_patients

    reps = int(eval_cfg.get("bootstrap_reps", 200)) if bootstrap_reps is None else int(bootstrap_reps)
    ci: Dict[str, Any] = {}
    if reps > 0 and group_col is not None:
        ci = bootstrap_ci(
            y_true,
            y_prob,
            df[group_col].astype(str).to_numpy(),
            n_reps=reps,
            seed=int(cfg.get("seed", 42)),
            any_weight=any_weight,
        )

    out_dir = Path(out_dir) if out_dir is not None else Path(checkpoint).resolve().parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    save_json(
        out_dir / "metrics.json",
        {
            "checkpoint": str(checkpoint),
            "checkpoint_epoch": ckpt.get("epoch"),
            "csv": str(csv_path),
            "device": str(device),
            "n_patients": n_patients,
            "bootstrap_reps": reps if ci else 0,
            "bootstrap_group": group_col,
            "tta": use_tta,
            "enforce_any": use_enforce_any,
            "metrics": metrics,
            "bootstrap_ci": ci,
        },
    )
    report = format_report_markdown(
        metrics,
        ci=ci,
        title="Evaluation report",
        n_patients=n_patients,
        n_bootstrap=reps if ci else 0,
    )
    (out_dir / "report.md").write_text(report + "\n", encoding="utf-8")

    if save_predictions:
        if "sop_instance_uid" in df.columns:
            ids = df["sop_instance_uid"].to_numpy()
        else:
            ids = np.arange(len(df))
        table = pd.DataFrame(
            {
                "sop_instance_uid": ids,
                "patient_id": df[group_col].to_numpy() if group_col else "",
                **{f"true_{label}": y_true[:, j] for j, label in enumerate(LABELS)},
                **{f"prob_{label}": y_prob[:, j] for j, label in enumerate(LABELS)},
            }
        )
        table.to_csv(out_dir / "predictions.csv", index=False)

    if verbose:
        print(report)
        print(f"Wrote {out_dir / 'metrics.json'}, {out_dir / 'report.md'}" + ("" if not save_predictions else f", {out_dir / 'predictions.csv'}"))

    return {"metrics": metrics, "bootstrap_ci": ci, "out_dir": str(out_dir)}


def run(args) -> None:
    evaluate_checkpoint(
        checkpoint=Path(args.checkpoint),
        csv_path=Path(args.csv),
        image_root=args.image_root,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        device_name=args.device,
        bootstrap_reps=args.bootstrap,
        tta=args.tta,
        enforce_any=args.enforce_any,
        max_samples=args.max_samples,
        save_predictions=not args.no_save_predictions,
    )

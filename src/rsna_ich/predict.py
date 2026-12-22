"""Predict hemorrhage probabilities for new CT slices (DICOM folder or CSV)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import make_dataloader
from .dicom_io import read_header
from .engine import predict_loader
from .labels import LABELS, NUM_LABELS
from .model import build_model
from .utils import load_checkpoint, resolve_device

HELP = "Predict probabilities for a folder of DICOMs or a CSV with a 'path' column"


def add_args(parser) -> None:
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="DICOM folder (searched recursively) or CSV with a 'path' column")
    parser.add_argument("--image-root", default=None, help="Folder used to resolve relative paths from an input CSV")
    parser.add_argument("--out-csv", default="predictions.csv")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tta", action="store_true", help="Average predictions with the horizontally flipped image")
    parser.add_argument("--max-samples", type=int, default=0)


def predict_paths(
    checkpoint: Path,
    input_path: Path,
    image_root=None,
    out_csv: Path = Path("predictions.csv"),
    batch_size=None,
    workers=None,
    device_name="auto",
    tta=None,
    max_samples=0,
) -> pd.DataFrame:
    from .manifest import find_dicoms

    ckpt = load_checkpoint(checkpoint)
    cfg = ckpt["config"]
    data_cfg = dict(cfg["data"])
    eval_cfg = dict(cfg.get("eval", {}))
    device = resolve_device(device_name)
    input_path = Path(input_path)

    if input_path.is_dir():
        files = find_dicoms(input_path)
        if not files:
            raise FileNotFoundError(f"No .dcm files found under {input_path}")
        root = input_path
        rows = [{"path": p.relative_to(root).as_posix(), **read_header(p)} for p in files]
        df = pd.DataFrame(rows)
    elif input_path.is_file():
        df = pd.read_csv(input_path)
        if "path" not in df.columns:
            raise ValueError(f"{input_path} needs a 'path' column with DICOM paths")
        root = image_root if image_root is not None else data_cfg.get("image_root")
    else:
        raise FileNotFoundError(f"input not found: {input_path}")

    if max_samples and int(max_samples) > 0:
        df = df.iloc[: int(max_samples)].reset_index(drop=True)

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

    model = build_model(
        arch=ckpt.get("arch", "resnet50"),
        num_classes=NUM_LABELS,
        pretrained=False,
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    use_tta = bool(eval_cfg.get("tta", False)) if tta is None else bool(tta)
    _, y_prob = predict_loader(model, loader, device, use_amp=use_amp, tta=use_tta)

    output = pd.DataFrame({"path": df["path"].to_numpy()})
    if "sop_instance_uid" in df.columns:
        output.insert(0, "sop_instance_uid", df["sop_instance_uid"].to_numpy())
    for column in ("patient_id", "study_instance_uid"):
        if column in df.columns:
            output[column] = df[column].to_numpy()
    for j, label in enumerate(LABELS):
        output[f"prob_{label}"] = y_prob[:, j].astype(np.float64)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(out_csv, index=False)
    return output


def run(args) -> None:
    output = predict_paths(
        checkpoint=Path(args.checkpoint),
        input_path=Path(args.input),
        image_root=args.image_root,
        out_csv=Path(args.out_csv),
        batch_size=args.batch_size,
        workers=args.workers,
        device_name=args.device,
        tta=True if args.tta else None,
        max_samples=args.max_samples,
    )
    print(f"Wrote {len(output)} predictions to {args.out_csv}")

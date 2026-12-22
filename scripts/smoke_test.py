#!/usr/bin/env python3
"""End-to-end smoke test on synthetic DICOMs.

Needs no real dataset, no GPU and no network.  It creates a tiny synthetic
dataset (10 patients, 6 labels, nested DICOM folders), then runs every CLI
command in order and checks the outputs:

    manifest -> split -> train (1 epoch, random-init ResNet-50) -> evaluate -> predict

Run from the repository root::

    python scripts/smoke_test.py

The synthetic images are random noise, so the metrics only prove that the
pipeline runs and reports numbers - they say nothing about real performance.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

# The synthetic files use RSNA-style IDs ("ID_...") in DICOM UID fields, like the real dataset.
warnings.filterwarnings("ignore", message="Invalid value for VR UI")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
LABELS = ("any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural")
SUBTYPES = LABELS[1:]

# Patients cycle through these subtype sets (index 0 and 1 share "subdural" so
# the stratification has more than one patient in the rarest stratum).
PATIENT_PATTERNS = [
    ("subdural",),
    ("subdural",),
    ("epidural",),
    ("intraparenchymal",),
    ("intraventricular",),
    ("subarachnoid",),
    ("subdural", "subarachnoid"),
    (),
    (),
    (),
]


def write_synthetic_dicom(path: Path, stored: np.ndarray, patient_id: str, study_uid: str, series_uid: str, sop_uid: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.PatientID = patient_id
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = "CT"
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = -1024.0
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.Rows, ds.Columns = int(stored.shape[0]), int(stored.shape[1])
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = stored.astype(np.uint16).tobytes()
    try:
        ds.save_as(str(path), enforce_file_format=True)
    except TypeError:  # pydicom 2.x
        ds.save_as(str(path), write_like_original=False)


def make_dataset(root: Path, image_size: int = 64, slices_per_study: int = 4, seed: int = 0) -> Path:
    """Write DICOMs + a stage_2_train.csv file. Returns the labels CSV path."""
    rng = np.random.default_rng(seed)
    images = root / "images"
    label_rows = []
    for i, subtypes in enumerate(PATIENT_PATTERNS):
        patient_id = f"ID_pat{i:05d}"
        study_uid = f"ID_stu{i:05d}"
        series_uid = f"ID_ser{i:05d}"
        for k in range(slices_per_study):
            sop_uid = f"ID_sop{i:05d}{k:02d}"
            # Stored values between 0 and ~2500 -> HU between -1024 and ~1500.
            stored = rng.integers(0, 2500, size=(image_size, image_size), dtype=np.uint16)
            # A bright "bleed" blob on positive slices.
            if k == 0 and subtypes:
                stored[image_size // 4 : image_size // 2, image_size // 4 : image_size // 2] = 1100
            subdir = images / study_uid if i % 2 == 0 else images  # mix nested and flat layouts
            write_synthetic_dicom(subdir / f"{sop_uid}.dcm", stored, patient_id, study_uid, series_uid, sop_uid)

            active = set(subtypes) if k == 0 else set()
            for label in LABELS:
                positive = (label == "any" and bool(active)) or (label in active)
                label_rows.append({"ID": f"{sop_uid}_{label}", "Label": int(positive)})

    labels_csv = root / "stage_2_train.csv"
    pd.DataFrame(label_rows).to_csv(labels_csv, index=False)
    return labels_csv


def run_cli(args, env):
    command = [sys.executable, "-m", "rsna_ich", *args]
    print("\n$ " + " ".join(command[2:]))
    result = subprocess.run(command, env=env, cwd=str(REPO_ROOT))
    if result.returncode != 0:
        raise SystemExit(f"command failed with exit code {result.returncode}: {' '.join(args)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-tmp", action="store_true", help="Keep the temporary folder for inspection")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    tmp = Path(tempfile.mkdtemp(prefix="rsna_ich_smoke_"))
    print(f"Temporary folder: {tmp}")
    try:
        images = tmp / "images"
        labels_csv = make_dataset(tmp, image_size=args.image_size)
        manifest_csv = tmp / "manifest.csv"
        splits_dir = tmp / "splits"
        run_dir = tmp / "run"

        # 1. Manifest from DICOM headers + labels (nested and flat folders).
        run_cli(
            ["manifest", "--image-root", str(images), "--labels-csv", str(labels_csv), "--out-csv", str(manifest_csv), "--workers", "0"],
            env,
        )
        manifest = pd.read_csv(manifest_csv)
        assert len(manifest) == len(PATIENT_PATTERNS) * 4, manifest.shape
        assert manifest["patient_id"].nunique() == len(PATIENT_PATTERNS)
        assert manifest["path"].str.endswith(".dcm").all()
        assert list(manifest.columns) == ["sop_instance_uid", "path", "patient_id", "study_instance_uid", "series_instance_uid", *LABELS]

        # 2. Patient-level split.
        run_cli(["split", "--manifest", str(manifest_csv), "--out-dir", str(splits_dir), "--val-fraction", "0.3", "--seed", "7"], env)
        train_df = pd.read_csv(splits_dir / "train.csv")
        val_df = pd.read_csv(splits_dir / "val.csv")
        assert set(train_df["patient_id"]).isdisjoint(set(val_df["patient_id"]))
        assert len(train_df) + len(val_df) == len(manifest)
        assert (train_df["any"] > 0.5).any() and (val_df["any"] > 0.5).any()

        # 3. Train one epoch of a randomly initialised ResNet-50 on CPU.
        run_cli(
            [
                "train",
                "--config", str(REPO_ROOT / "configs" / "resnet50.yaml"),
                "--train-csv", str(splits_dir / "train.csv"),
                "--val-csv", str(splits_dir / "val.csv"),
                "--image-root", str(images),
                "--out-dir", str(run_dir),
                "--epochs", str(args.epochs),
                "--batch-size", "4",
                "--workers", "0",
                "--image-size", str(args.image_size),
                "--no-pretrained",
                "--set", "train.eval_batch_size=8",
                "--set", "train.amp=false",
                "--set", "train.log_every=0",
                "--set", "eval.bootstrap_reps=0",
            ],
            env,
        )
        assert (run_dir / "best.pt").is_file() and (run_dir / "last.pt").is_file()
        assert (run_dir / "history.csv").is_file() and (run_dir / "report.md").is_file()
        history = pd.read_csv(run_dir / "history.csv")
        assert len(history) == args.epochs
        assert np.isfinite(history["train_loss"]).all()

        # 4. Evaluate with log loss, per-subtype AUC and patient-level bootstrap CIs.
        eval_dir = run_dir / "eval"
        run_cli(
            [
                "evaluate",
                "--checkpoint", str(run_dir / "best.pt"),
                "--csv", str(splits_dir / "val.csv"),
                "--image-root", str(images),
                "--out-dir", str(eval_dir),
                "--batch-size", "4",
                "--workers", "0",
                "--bootstrap", "25",
                "--device", "cpu",
            ],
            env,
        )
        payload = json.loads((eval_dir / "metrics.json").read_text())
        metrics = payload["metrics"]
        assert metrics["n_samples"] == len(val_df)
        assert metrics["n_patients"] == val_df["patient_id"].nunique()
        assert np.isfinite(metrics["log_loss_any"]) and 0.0 < metrics["log_loss_any"] < 10.0
        assert np.isfinite(metrics["log_loss_weighted"])
        assert 0.0 <= metrics["auc_any"] <= 1.0 or np.isnan(metrics["auc_any"])
        assert set(metrics["roc_auc"]) == set(LABELS)
        assert "log_loss_any" in payload["bootstrap_ci"]
        assert payload["bootstrap_ci"]["log_loss_any"]["low"] <= payload["bootstrap_ci"]["log_loss_any"]["high"]
        predictions = pd.read_csv(eval_dir / "predictions.csv")
        assert len(predictions) == len(val_df)
        for label in LABELS:
            assert f"prob_{label}" in predictions.columns
            assert predictions[f"prob_{label}"].between(0.0, 1.0).all()
        report = (eval_dir / "report.md").read_text()
        assert "Log loss - any" in report and "ROC-AUC - macro over 5 subtypes" in report
        for subtype in SUBTYPES:
            assert f"| {subtype} |" in report

        # 5. Predict on an unlabelled DICOM folder.
        predictions_csv = run_dir / "inference" / "predictions.csv"
        run_cli(
            [
                "predict",
                "--checkpoint", str(run_dir / "best.pt"),
                "--input", str(images),
                "--out-csv", str(predictions_csv),
                "--batch-size", "5",
                "--workers", "0",
                "--device", "cpu",
            ],
            env,
        )
        inference = pd.read_csv(predictions_csv)
        assert len(inference) == len(manifest)
        assert list(inference.columns) == ["sop_instance_uid", "path", "patient_id", "study_instance_uid", *[f"prob_{l}" for l in LABELS]]

        print("\nSMOKE TEST PASSED")
        print(f"  validation slices: {metrics['n_samples']} | patients: {metrics['n_patients']}")
        print(f"  val log loss (any): {metrics['log_loss_any']:.4f} | weighted: {metrics['log_loss_weighted']:.4f}")
        print(f"  val ROC-AUC (any): {metrics['auc_any']:.4f} | macro subtypes: {metrics['auc_macro_subtypes']:.4f}")
        print("  (synthetic noise data: numbers only prove the pipeline runs)")
    finally:
        if args.keep_tmp:
            print(f"Kept temporary folder: {tmp}")
        else:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

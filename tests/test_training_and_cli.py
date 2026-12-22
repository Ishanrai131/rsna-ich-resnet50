"""Regression tests for training, resume, dropout round-trip, augmentation, and CLI fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pydicom
import pytest
import torch
from pydicom.multival import MultiValue

from rsna_ich.__main__ import build_parser
from rsna_ich.config import DEFAULT_CONFIG, load_config
from rsna_ich.dataset import ICHSliceDataset
from rsna_ich.dicom_io import read_windowed_image
from rsna_ich.evaluate import evaluate_checkpoint
from rsna_ich.labels import LABELS
from rsna_ich.metrics import compute_metrics, enforce_any_consistency, format_metrics_line
from rsna_ich.model import build_model
from rsna_ich.predict import predict_paths
from rsna_ich.train import lr_factor
from rsna_ich.train import run as run_train
from rsna_ich.utils import save_checkpoint


def _make_mini_dataset(tmp_path: Path, dicom_writer, new_uid, n_patients: int = 4, size: int = 32):
    images = tmp_path / "images"
    rows = []
    for p in range(n_patients):
        pat = f"PAT-{p}"
        study = new_uid()
        series = new_uid()
        for k in range(2):
            sop = new_uid()
            rel = f"{sop}.dcm"
            pixels = np.full((size, size), 1024 + 40 + 10 * p + k, dtype=np.uint16)
            dicom_writer(images / rel, pixels, pat, study, series, sop)
            active = p % 2 == 0 and k == 0
            row = {
                "sop_instance_uid": sop,
                "path": rel,
                "patient_id": pat,
                "study_instance_uid": study,
                "series_instance_uid": series,
                **{label: float(active and label in ("any", "subdural")) for label in LABELS},
            }
            rows.append(row)
    df = pd.DataFrame(rows)
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    df[df["patient_id"].isin(["PAT-0", "PAT-1"])].to_csv(train_csv, index=False)
    df[df["patient_id"].isin(["PAT-2", "PAT-3"])].to_csv(val_csv, index=False)
    return images, train_csv, val_csv


# --------------------------------------------------------------------------- dropout round-trip


def test_dropout_checkpoint_roundtrip_eval_and_predict(tmp_path, dicom_writer, new_uid):
    images, _, val_csv = _make_mini_dataset(tmp_path, dicom_writer, new_uid, n_patients=4, size=32)
    cfg = load_config(None, ["model.dropout=0.25", "model.pretrained=false", "data.image_size=32", "data.num_workers=0"])
    cfg["data"]["image_root"] = str(images)
    model = build_model(pretrained=False, dropout=0.25)
    ckpt_path = tmp_path / "best.pt"
    save_checkpoint(
        {
            "model_state_dict": model.state_dict(),
            "arch": "resnet50",
            "config": cfg,
            "epoch": 1,
        },
        ckpt_path,
    )

    eval_out = evaluate_checkpoint(
        ckpt_path,
        val_csv,
        image_root=images,
        out_dir=tmp_path / "eval",
        batch_size=2,
        workers=0,
        device_name="cpu",
        bootstrap_reps=0,
        enforce_any=True,
        verbose=False,
    )
    assert eval_out["metrics"]["n_samples"] == 4
    payload = json.loads((tmp_path / "eval" / "metrics.json").read_text())
    assert payload["enforce_any"] is True

    preds = predict_paths(
        ckpt_path,
        images,
        out_csv=tmp_path / "preds.csv",
        batch_size=2,
        workers=0,
        device_name="cpu",
        enforce_any=True,
    )
    assert len(preds) == 8
    subtype_max = preds[[f"prob_{s}" for s in LABELS[1:]]].max(axis=1)
    assert (preds["prob_any"] >= subtype_max - 1e-12).all()


# --------------------------------------------------------------------------- lr_factor


def test_lr_factor_warmup_actually_warms_up():
    assert lr_factor(0, total_epochs=12, warmup_epochs=0.0) == pytest.approx(1.0)
    assert lr_factor(12, total_epochs=12, warmup_epochs=0.0) == pytest.approx(0.0)

    # With warmup_epochs=1.0, epoch 0 must be strictly less than peak LR (1.0).
    assert lr_factor(0, total_epochs=12, warmup_epochs=1.0) == pytest.approx(0.5)
    assert lr_factor(1, total_epochs=12, warmup_epochs=1.0) == pytest.approx(1.0)
    assert lr_factor(12, total_epochs=12, warmup_epochs=1.0) == pytest.approx(0.0)

    # With warmup_epochs=2.0, LR ramps linearly up to peak at epoch 2.
    assert lr_factor(0, total_epochs=10, warmup_epochs=2.0) == pytest.approx(1 / 3)
    assert lr_factor(1, total_epochs=10, warmup_epochs=2.0) == pytest.approx(2 / 3)
    assert lr_factor(2, total_epochs=10, warmup_epochs=2.0) == pytest.approx(1.0)


# --------------------------------------------------------------------------- resume


def test_resume_preserves_best_checkpoint_and_history(tmp_path, dicom_writer, new_uid):
    images, train_csv, val_csv = _make_mini_dataset(tmp_path, dicom_writer, new_uid, n_patients=4, size=32)
    out_dir = tmp_path / "run"

    def make_args(epochs: int, resume: str | None = None):
        return SimpleNamespace(
            config=None,
            train_csv=str(train_csv),
            val_csv=str(val_csv),
            image_root=str(images),
            out_dir=str(out_dir),
            epochs=epochs,
            batch_size=2,
            lr=1e-4,
            image_size=32,
            workers=0,
            device="cpu",
            seed=42,
            no_pretrained=True,
            max_steps=1,
            resume=resume,
            overrides=[
                "train.eval_batch_size=4",
                "train.amp=false",
                "train.log_every=0",
                "train.patience=0",
                "eval.bootstrap_reps=0",
            ],
        )

    run_train(make_args(epochs=1))
    history1 = pd.read_csv(out_dir / "history.csv")
    assert list(history1["epoch"]) == [1]

    # Artificially mark epoch 1's best_score as unbeatable so epoch 2 must NOT overwrite best.pt.
    last_ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    last_ckpt["best_score"] = -1.0
    last_ckpt["best_epoch"] = 1
    last_ckpt["bad_epochs"] = 0
    torch.save(last_ckpt, out_dir / "last.pt")

    run_train(make_args(epochs=2, resume=str(out_dir / "last.pt")))

    history2 = pd.read_csv(out_dir / "history.csv")
    assert list(history2["epoch"]) == [1, 2]
    assert history2.loc[1, "is_best"] == False  # noqa: E712

    resumed_last = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert resumed_last["epoch"] == 2
    assert resumed_last["best_epoch"] == 1
    assert resumed_last["best_score"] == pytest.approx(-1.0)
    assert resumed_last["bad_epochs"] == 1
    assert "scheduler_state_dict" in resumed_last

    best_ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    assert best_ckpt["epoch"] == 1


# --------------------------------------------------------------------------- augmentation & metrics


def test_dataset_affine_disabled_is_exact_identity(tmp_path, dicom_writer, new_uid):
    images, train_csv, _ = _make_mini_dataset(tmp_path, dicom_writer, new_uid, n_patients=2, size=32)
    df = pd.read_csv(train_csv)
    ds_eval = ICHSliceDataset(
        df, images, image_size=32, train=False, imagenet_norm=False, hflip=False,
        affine_degrees=0.0, affine_translate=0.0, affine_scale=0.0, noise_std=0.0,
    )
    ds_train = ICHSliceDataset(
        df, images, image_size=32, train=True, imagenet_norm=False, hflip=False,
        affine_degrees=0.0, affine_translate=0.0, affine_scale=0.0, noise_std=0.0,
    )
    x_eval, _ = ds_eval[0]
    x_train, _ = ds_train[0]
    assert torch.equal(x_eval, x_train)


def test_format_metrics_line_distinct_subtypes():
    y = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [1, 0, 0, 1, 1, 1]], dtype=np.float64)
    p = np.full_like(y, 0.5)
    line = format_metrics_line(compute_metrics(y, p))
    for abbr in ("EDH", "IPH", "IVH", "SAH", "SDH"):
        assert f"{abbr} " in line
    assert "intr " not in line


def test_enforce_any_consistency():
    probs = np.array([[0.1, 0.8, 0.2, 0.1, 0.0, 0.3], [0.9, 0.1, 0.2, 0.0, 0.0, 0.1]], dtype=np.float32)
    fixed = enforce_any_consistency(probs)
    np.testing.assert_allclose(fixed[:, 0], [0.8, 0.9])
    # Original array must not be mutated.
    assert probs[0, 0] == pytest.approx(0.1)


# --------------------------------------------------------------------------- config validation


def test_config_validation_new_fields():
    assert DEFAULT_CONFIG["data"]["affine_scale"] == pytest.approx(0.1)
    assert DEFAULT_CONFIG["train"]["amp_dtype"] == "float16"

    with pytest.raises(ValueError, match="pos_weight"):
        load_config(None, ["train.pos_weight=[1, 0, 1, 1, 1, 1]"])
    with pytest.raises(ValueError, match="pos_weight"):
        load_config(None, ["train.pos_weight=[1, -2, 1, 1, 1, 1]"])
    with pytest.raises(ValueError, match="pos_weight"):
        load_config(None, ["train.pos_weight=[true, 1, 1, 1, 1, 1]"])
    with pytest.raises(ValueError, match="pos_weight"):
        load_config(None, [f"train.pos_weight=[1, {math.nan}, 1, 1, 1, 1]"])
    with pytest.raises(ValueError, match="amp_dtype"):
        load_config(None, ["train.amp_dtype=fp8"])
    with pytest.raises(ValueError, match="affine_scale"):
        load_config(None, ["data.affine_scale=1.0"])
    with pytest.raises(ValueError, match="affine_scale"):
        load_config(None, ["data.affine_scale=-0.1"])


# --------------------------------------------------------------------------- DICOM I/O & predict robustness


def test_multivalue_rescale_tags(tmp_path, dicom_writer, new_uid):
    pixels = np.full((2, 2), 1064, dtype=np.uint16)
    path = dicom_writer(tmp_path / "mv.dcm", pixels, "P1", new_uid(), new_uid(), new_uid())
    ds = pydicom.dcmread(str(path))
    ds.RescaleSlope = MultiValue(float, [1.0, 2.0])
    ds.RescaleIntercept = MultiValue(float, [-1024.0, -500.0])
    ds.save_as(str(path))

    image = read_windowed_image(path)
    # HU = 1064 * 1.0 - 1024.0 = 40 -> brain window (40, 80) center = 0.5
    np.testing.assert_allclose(image[0], np.full((2, 2), 0.5), atol=1e-6)


def test_predict_skips_unreadable_dicom(tmp_path, dicom_writer, new_uid):
    images, _, _ = _make_mini_dataset(tmp_path, dicom_writer, new_uid, n_patients=2, size=32)
    (images / "corrupt.dcm").write_bytes(b"not a valid dicom file")

    cfg = load_config(None, ["model.pretrained=false", "data.image_size=32", "data.num_workers=0"])
    cfg["data"]["image_root"] = str(images)
    ckpt_path = tmp_path / "best.pt"
    save_checkpoint({"model_state_dict": build_model(pretrained=False).state_dict(), "arch": "resnet50", "config": cfg}, ckpt_path)

    preds = predict_paths(ckpt_path, images, out_csv=tmp_path / "out.csv", batch_size=2, workers=0, device_name="cpu")
    assert len(preds) == 4  # 4 valid slices; corrupt.dcm skipped


# --------------------------------------------------------------------------- CLI flag toggles


def test_cli_boolean_optional_flags():
    parser = build_parser()
    for cmd in ("evaluate", "predict"):
        base = [cmd, "--checkpoint", "c.pt", "--csv" if cmd == "evaluate" else "--input", "x"]
        assert getattr(parser.parse_args(base), "tta") is None
        assert getattr(parser.parse_args(base + ["--tta"]), "tta") is True
        assert getattr(parser.parse_args(base + ["--no-tta"]), "tta") is False
        assert getattr(parser.parse_args(base), "enforce_any") is None
        assert getattr(parser.parse_args(base + ["--enforce-any"]), "enforce_any") is True
        assert getattr(parser.parse_args(base + ["--no-enforce-any"]), "enforce_any") is False

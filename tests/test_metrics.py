"""Tests for log loss, ROC-AUC, bootstrap confidence intervals and report formatting."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from rsna_ich.config import load_config
from rsna_ich.labels import LABELS, SUBTYPES
from rsna_ich.metrics import (
    bootstrap_ci,
    compute_metrics,
    format_report_markdown,
    weighted_log_loss,
)
from rsna_ich.train import monitor_score


def make_predictions(n: int = 240, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, len(LABELS))) < 0.25).astype(np.float64)
    y[:, 0] = (y[:, 1:].max(axis=1) > 0).astype(np.float64)
    y[:5, 1] = 1.0  # make sure every subtype has positives
    y[5:10, 2] = 1.0
    y[10:15, 3] = 1.0
    y[15:20, 4] = 1.0
    y[20:25, 5] = 1.0
    y[:, 0] = (y[:, 1:].max(axis=1) > 0).astype(np.float64)
    prob = np.clip(0.2 + 0.6 * y + rng.normal(0.0, 0.15, size=y.shape), 1e-3, 1 - 1e-3)
    return y, prob


def test_metrics_match_sklearn():
    y, prob = make_predictions()
    metrics = compute_metrics(y, prob, any_weight=2.0)

    assert metrics["log_loss_any"] == pytest.approx(log_loss(y[:, 0], prob[:, 0], labels=[0, 1]), rel=1e-9)
    for j, label in enumerate(LABELS):
        assert metrics["log_loss"][label] == pytest.approx(
            log_loss(y[:, j], prob[:, j], labels=[0, 1]), rel=1e-9
        )
        assert metrics["roc_auc"][label] == pytest.approx(roc_auc_score(y[:, j], prob[:, j]), rel=1e-12)
        assert metrics["average_precision"][label] == pytest.approx(
            average_precision_score(y[:, j], prob[:, j]), rel=1e-12
        )

    expected_weighted = (2.0 * metrics["log_loss"]["any"] + sum(metrics["log_loss"][s] for s in SUBTYPES)) / 7.0
    assert metrics["log_loss_weighted"] == pytest.approx(expected_weighted, rel=1e-12)
    assert weighted_log_loss(metrics["log_loss"], 2.0) == pytest.approx(expected_weighted, rel=1e-12)

    macro = float(np.mean([metrics["roc_auc"][s] for s in SUBTYPES]))
    assert metrics["auc_macro_subtypes"] == pytest.approx(macro, rel=1e-12)
    assert metrics["n_samples"] == y.shape[0]
    assert metrics["auc_any"] > 0.8


def test_perfect_predictions_and_single_class_label():
    y, _ = make_predictions(120)
    perfect = np.where(y > 0.5, 1.0 - 1e-6, 1e-6)
    metrics = compute_metrics(y, perfect)
    assert metrics["log_loss_any"] < 1e-5
    assert metrics["auc_any"] == pytest.approx(1.0)
    assert all(metrics["roc_auc"][s] == pytest.approx(1.0) for s in SUBTYPES)

    # Epidural has no positive slice -> AUC and PR-AUC are undefined, not zero.
    y_no_epidural = y.copy()
    y_no_epidural[:, 1] = 0.0
    metrics2 = compute_metrics(y_no_epidural, perfect)
    assert np.isnan(metrics2["roc_auc"]["epidural"])
    assert np.isnan(metrics2["average_precision"]["epidural"])
    assert np.isfinite(metrics2["auc_macro_subtypes"])
    assert metrics2["auc_macro_subtypes"] == pytest.approx(
        np.mean([metrics2["roc_auc"][s] for s in SUBTYPES if s != "epidural"])
    )


def test_shape_validation():
    y, prob = make_predictions(10)
    with pytest.raises(ValueError):
        compute_metrics(y[:, :5], prob[:, :5])
    with pytest.raises(ValueError):
        compute_metrics(y, prob[:5])


def test_bootstrap_ci_patient_level():
    y, prob = make_predictions(300, seed=3)
    groups = np.repeat(np.arange(60), 5)
    metrics = compute_metrics(y, prob)
    ci = bootstrap_ci(y, prob, groups, n_reps=80, seed=42)

    expected_keys = {"log_loss_any", "log_loss_weighted", "auc_any", *[f"auc_{s}" for s in SUBTYPES]}
    assert set(ci) == expected_keys
    for key, bounds in ci.items():
        assert bounds["low"] <= bounds["high"], key
        assert 0 < bounds["n_valid_reps"] <= 80
    assert ci["log_loss_any"]["low"] <= metrics["log_loss_any"] <= ci["log_loss_any"]["high"]
    assert ci["auc_any"]["low"] <= metrics["auc_any"] <= ci["auc_any"]["high"]

    again = bootstrap_ci(y, prob, groups, n_reps=80, seed=42)
    assert again == ci
    assert bootstrap_ci(y, prob, groups, n_reps=0) == {}

    with pytest.raises(ValueError):
        bootstrap_ci(y, prob, groups[:-1], n_reps=5)


def test_report_markdown_contains_all_metrics():
    y, prob = make_predictions(120)
    metrics = compute_metrics(y, prob)
    ci = bootstrap_ci(y, prob, np.repeat(np.arange(24), 5), n_reps=10, seed=1)
    report = format_report_markdown(metrics, ci=ci, title="Test report", n_patients=24, n_bootstrap=10)
    assert "# Test report" in report
    assert "Log loss - any" in report
    assert "ROC-AUC - macro over 5 subtypes" in report
    for label in LABELS:
        assert f"| {label} |" in report
    assert "patient-level cluster bootstrap" in report


def test_monitor_score_direction():
    metrics = {"log_loss_weighted": 0.30, "auc_any": 0.95}
    assert monitor_score(metrics, "log_loss_weighted") == pytest.approx(0.30)
    assert monitor_score(metrics, "auc_any") == pytest.approx(-0.95)
    # Lower log loss is better; higher AUC is better.
    better = {"log_loss_weighted": 0.20, "auc_any": 0.97}
    for name in ("log_loss_weighted", "auc_any"):
        assert monitor_score(better, name) < monitor_score(metrics, name)
    assert monitor_score({"log_loss_weighted": float("nan")}, "log_loss_weighted") == float("inf")


def test_config_overrides():
    cfg = load_config("configs/resnet50.yaml", ["train.epochs=3", "model.pretrained=false", "data.image_size=128"])
    assert cfg["train"]["epochs"] == 3
    assert cfg["model"]["pretrained"] is False
    assert cfg["data"]["image_size"] == 128
    assert cfg["data"]["windows"] == [[40.0, 80.0], [80.0, 200.0], [600.0, 2800.0]]
    assert cfg["seed"] == 42
    with pytest.raises(ValueError):
        load_config(None, ["train.monitor=unknown_metric"])
    with pytest.raises(ValueError):
        load_config(None, ["bad_override_without_equals"])
    with pytest.raises(ValueError):
        load_config(None, ["data.windows=[[40, 80]]"])

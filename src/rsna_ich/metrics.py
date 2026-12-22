"""Reliability metrics for multi-label hemorrhage prediction.

Reported metrics (all at slice level, on a patient-level held-out set):

* binary log loss for ``any`` - the primary measure of calibration;
* weighted log loss - ``(any_weight * LL_any + sum(LL_subtypes)) / (any_weight + 5)``
  (the RSNA weighting: ``any`` counts twice);
* mean log loss over the six labels;
* per-label log loss, ROC-AUC, PR-AUC (average precision) and Brier score;
* macro ROC-AUC over the five subtypes;
* patient-level cluster bootstrap 95% confidence intervals: patients (not
  slices) are resampled with replacement, which respects the correlation
  between slices of the same scan.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .labels import LABELS, NUM_LABELS, SUBTYPES

EPS = 1e-7


def truncate_probs(probs: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Clip probabilities away from 0 and 1 so logarithms stay finite."""
    return np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)


def binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = EPS) -> float:
    """Mean binary cross-entropy (same definition as ``sklearn.metrics.log_loss``)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = truncate_probs(y_prob, eps)
    if y.size == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """ROC-AUC, or ``nan`` when only one class is present."""
    y = np.asarray(y_true)
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, y_prob))


def safe_average_precision(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """PR-AUC (average precision), or ``nan`` when no positive sample exists."""
    y = np.asarray(y_true)
    if y.size == 0 or not np.any(y > 0.5):
        return float("nan")
    return float(average_precision_score((y > 0.5).astype(np.int64), y_prob))


def _nanmean(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanmean(array))


def weighted_log_loss(log_losses: Mapping[str, float], any_weight: float = 2.0) -> float:
    """Weighted log loss: ``any`` gets ``any_weight``, every subtype gets 1."""
    total = float(any_weight) * float(log_losses["any"]) + sum(
        float(log_losses[label]) for label in SUBTYPES
    )
    return total / (float(any_weight) + len(SUBTYPES))


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    any_weight: float = 2.0,
    eps: float = EPS,
) -> Dict[str, Any]:
    """All headline metrics for label matrix ``[N, 6]`` and probability matrix ``[N, 6]``."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.shape != y_prob.shape or y_true.ndim != 2 or y_true.shape[1] != NUM_LABELS:
        raise ValueError(
            f"expected y_true and y_prob with shape [N, {NUM_LABELS}], got {y_true.shape} and {y_prob.shape}"
        )

    log_losses = {label: binary_log_loss(y_true[:, j], y_prob[:, j], eps) for j, label in enumerate(LABELS)}
    roc_aucs = {label: safe_roc_auc(y_true[:, j], y_prob[:, j]) for j, label in enumerate(LABELS)}
    pr_aucs = {label: safe_average_precision(y_true[:, j], y_prob[:, j]) for j, label in enumerate(LABELS)}
    prevalence = {label: float(np.mean(y_true[:, j] > 0.5)) for j, label in enumerate(LABELS)}
    brier = {
        label: float(np.mean((truncate_probs(y_prob[:, j], eps) - y_true[:, j]) ** 2))
        for j, label in enumerate(LABELS)
    }

    subtype_aucs = [roc_aucs[label] for label in SUBTYPES]
    return {
        "n_samples": int(y_true.shape[0]),
        "log_loss_any": log_losses["any"],
        "log_loss_weighted": weighted_log_loss(log_losses, any_weight),
        "log_loss_mean": _nanmean(list(log_losses.values())),
        "auc_any": roc_aucs["any"],
        "auc_macro_subtypes": _nanmean(subtype_aucs),
        "average_precision_any": pr_aucs["any"],
        "average_precision_macro_subtypes": _nanmean([pr_aucs[label] for label in SUBTYPES]),
        "brier_any": brier["any"],
        "log_loss": log_losses,
        "roc_auc": roc_aucs,
        "average_precision": pr_aucs,
        "prevalence": prevalence,
        "brier": brier,
        "any_weight": float(any_weight),
    }


def _group_indices(groups: np.ndarray) -> List[np.ndarray]:
    """Row indices of each unique group (e.g. each patient)."""
    _, codes = np.unique(groups, return_inverse=True)
    return [np.flatnonzero(codes == code) for code in range(int(codes.max()) + 1)]


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    n_reps: int = 200,
    seed: int = 42,
    any_weight: float = 2.0,
    alpha: float = 0.05,
    eps: float = EPS,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Patient-level (cluster) bootstrap confidence intervals.

    Parameters
    ----------
    groups:
        Group identifier per slice (``patient_id``).  Groups are resampled with
        replacement; all slices of a sampled patient stay together.

    Returns
    -------
    dict
        ``metric -> {"low": ..., "high": ..., "n_valid_reps": ...}`` for
        ``log_loss_any``, ``log_loss_weighted``, ``auc_any`` and ``auc_<subtype>``.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    groups = np.asarray(groups)
    if y_true.shape[0] != groups.shape[0]:
        raise ValueError("groups must have one entry per row")
    if int(n_reps) <= 0:
        return {}

    members = _group_indices(groups)
    n_groups = len(members)
    rng = np.random.default_rng(int(seed))

    keys = ["log_loss_any", "log_loss_weighted", "auc_any", *[f"auc_{label}" for label in SUBTYPES]]
    samples: Dict[str, List[float]] = {key: [] for key in keys}

    for _ in range(int(n_reps)):
        chosen = rng.integers(0, n_groups, size=n_groups)
        rows = np.concatenate([members[group] for group in chosen])
        yt = y_true[rows]
        yp = y_prob[rows]
        losses = {label: binary_log_loss(yt[:, j], yp[:, j], eps) for j, label in enumerate(LABELS)}
        samples["log_loss_any"].append(losses["any"])
        samples["log_loss_weighted"].append(weighted_log_loss(losses, any_weight))
        samples["auc_any"].append(safe_roc_auc(yt[:, 0], yp[:, 0]))
        for j, label in enumerate(SUBTYPES, start=1):
            samples[f"auc_{label}"].append(safe_roc_auc(yt[:, j], yp[:, j]))

    result: Dict[str, Dict[str, Optional[float]]] = {}
    for key, values in samples.items():
        array = np.asarray(values, dtype=np.float64)
        valid = array[~np.isnan(array)]
        if valid.size == 0:
            result[key] = {"low": None, "high": None, "n_valid_reps": 0}
        else:
            result[key] = {
                "low": float(np.percentile(valid, 100.0 * alpha / 2.0)),
                "high": float(np.percentile(valid, 100.0 * (1.0 - alpha / 2.0))),
                "n_valid_reps": int(valid.size),
            }
    return result


# --------------------------------------------------------------------------- reporting

def _fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_ci(ci: Optional[Mapping[str, Any]], key: str, digits: int = 4) -> str:
    if not ci or key not in ci or ci[key].get("low") is None:
        return "-"
    return f"[{_fmt(ci[key]['low'], digits)}, {_fmt(ci[key]['high'], digits)}]"


def format_report_markdown(
    metrics: Mapping[str, Any],
    ci: Optional[Mapping[str, Mapping[str, Any]]] = None,
    title: str = "Validation report",
    n_patients: Optional[int] = None,
    n_bootstrap: int = 0,
) -> str:
    """Turn a metrics dict (and optional bootstrap CIs) into a Markdown report."""
    lines: List[str] = [f"# {title}", ""]
    sample_line = f"- Slices evaluated: **{metrics['n_samples']}**"
    if n_patients is not None:
        sample_line += f" | Patients: **{n_patients}**"
    lines.append(sample_line)
    lines.append(
        f"- Weighted log loss formula: `({metrics.get('any_weight', 2.0):g} * LL_any + sum(LL_subtypes)) / "
        f"({metrics.get('any_weight', 2.0):g} + 5)`"
    )
    if n_bootstrap:
        lines.append(
            f"- 95% confidence intervals: patient-level cluster bootstrap, {n_bootstrap} resamples"
        )
    lines += [
        "",
        "## Headline metrics",
        "",
        "| Metric | Value | 95% CI |",
        "| --- | ---: | --- |",
        f"| Log loss - any (primary) | {_fmt(metrics['log_loss_any'])} | {_fmt_ci(ci, 'log_loss_any')} |",
        f"| Log loss - weighted | {_fmt(metrics['log_loss_weighted'])} | {_fmt_ci(ci, 'log_loss_weighted')} |",
        f"| Log loss - mean of 6 labels | {_fmt(metrics['log_loss_mean'])} | - |",
        f"| ROC-AUC - any | {_fmt(metrics['auc_any'])} | {_fmt_ci(ci, 'auc_any')} |",
        f"| ROC-AUC - macro over 5 subtypes | {_fmt(metrics['auc_macro_subtypes'])} | - |",
        f"| PR-AUC (average precision) - any | {_fmt(metrics['average_precision_any'])} | - |",
        f"| Brier score - any | {_fmt(metrics['brier_any'])} | - |",
        "",
        "## Per-label metrics",
        "",
        "| Label | Positive rate | Log loss | ROC-AUC | ROC-AUC 95% CI | PR-AUC |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for label in LABELS:
        lines.append(
            f"| {label} | {_fmt(metrics['prevalence'][label], 4)} | "
            f"{_fmt(metrics['log_loss'][label])} | {_fmt(metrics['roc_auc'][label])} | "
            f"{_fmt_ci(ci, 'auc_' + label)} | {_fmt(metrics['average_precision'][label])} |"
        )
    lines.append("")
    return "\n".join(lines)


SUBTYPE_SHORT_NAMES = {
    "epidural": "EDH",
    "intraparenchymal": "IPH",
    "intraventricular": "IVH",
    "subarachnoid": "SAH",
    "subdural": "SDH",
}


def enforce_any_consistency(y_prob: np.ndarray) -> np.ndarray:
    """Return a copy of ``y_prob`` with ``prob_any >= max(prob_subtypes)``."""
    probs = np.asarray(y_prob).copy()
    if probs.ndim != 2 or probs.shape[1] != NUM_LABELS:
        raise ValueError(f"expected y_prob with shape [N, {NUM_LABELS}], got {probs.shape}")
    if probs.shape[0] > 0:
        probs[:, 0] = np.maximum(probs[:, 0], probs[:, 1:].max(axis=1))
    return probs


def format_metrics_line(metrics: Mapping[str, Any]) -> str:
    """One-line summary used while training."""
    parts = [
        f"val weighted LL {_fmt(metrics['log_loss_weighted'])}",
        f"val any LL {_fmt(metrics['log_loss_any'])}",
        f"AUC any {_fmt(metrics['auc_any'])}",
        f"AUC macro {_fmt(metrics['auc_macro_subtypes'])}",
        "AUC subtype "
        + "/".join(
            f"{SUBTYPE_SHORT_NAMES.get(label, label[:4])} {_fmt(metrics['roc_auc'][label], 3)}"
            for label in SUBTYPES
        ),
    ]
    return " | ".join(parts)


def metrics_to_records(metrics: Mapping[str, Any]) -> pd.DataFrame:
    """Flat table of per-label metrics (useful for CSV exports)."""
    rows = []
    for label in LABELS:
        rows.append(
            {
                "label": label,
                "prevalence": metrics["prevalence"][label],
                "log_loss": metrics["log_loss"][label],
                "roc_auc": metrics["roc_auc"][label],
                "average_precision": metrics["average_precision"][label],
                "brier": metrics["brier"][label],
            }
        )
    return pd.DataFrame(rows)

"""Patient-level data splits (no patient or study may appear in two splits).

RSNA labels are per CT slice, and neighbouring slices of the same patient are
almost identical.  A random slice-level split would therefore leak information
between training and validation and inflate every metric.  All splits here
group slices by patient before assigning them to train/validation.

Stratification: each patient is described by the rarest hemorrhage subtype
that appears in any of the patient's slices (or ``none``).  Patients are
shuffled inside each stratum (seeded) and spread across the splits so that
rare subtypes are represented in both sets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .labels import LABELS, SUBTYPES

HELP = "Create a patient-level stratified train/validation split (or K cross-validation folds)"

# Columns that must be disjoint between train and validation.
LEAKAGE_CHECK_COLUMNS = (
    "patient_id",
    "study_instance_uid",
    "series_instance_uid",
    "sop_instance_uid",
)

SPLIT_SUMMARY_COLUMNS = ("split", "slices", "patients", "studies", *[f"rate_{l}" for l in LABELS])


def _group_table(df: pd.DataFrame, group_col: str) -> Tuple[pd.DataFrame, List[str]]:
    """One row per group: slice count, subtype presence and stratification stratum."""
    if group_col not in df.columns:
        raise ValueError(
            f"column '{group_col}' not found; the split needs a patient identifier "
            f"(available: {list(df.columns)})"
        )
    if df[group_col].isna().any():
        raise ValueError(f"column '{group_col}' contains missing values")
    missing = [c for c in SUBTYPES if c not in df.columns]
    if missing:
        raise ValueError(f"missing label columns: {missing}")

    grouped = df.groupby(group_col, sort=True)
    present = grouped[list(SUBTYPES)].max() > 0.5
    table = pd.DataFrame({"n_slices": grouped.size()})

    # Rarest subtype first; deterministic tie-break by LABELS order.
    prevalence = present.mean(axis=0)
    order = sorted(SUBTYPES, key=lambda s: (float(prevalence[s]), SUBTYPES.index(s)))
    values = present[order].to_numpy(dtype=bool)
    has_any = values.any(axis=1)
    rarest = np.asarray(order, dtype=object)[values.argmax(axis=1)]
    table["stratum"] = np.where(has_any, rarest, "none")
    return table, order


def _strata_order(order: List[str]) -> List[str]:
    return ["none", *order]


def assign_holdout(
    df: pd.DataFrame,
    val_fraction: float = 0.15,
    seed: int = 42,
    group_col: str = "patient_id",
) -> pd.DataFrame:
    """Add a ``split`` column with values ``train`` / ``val`` at patient level."""
    if not 0.0 < float(val_fraction) < 1.0:
        raise ValueError(f"val_fraction must be between 0 and 1, got {val_fraction}")
    table, order = _group_table(df, group_col)
    rng = np.random.default_rng(int(seed))

    assignment: Dict[Any, str] = {}
    for stratum in _strata_order(order):
        groups = table.index[table["stratum"] == stratum].to_numpy()
        if len(groups) == 0:
            continue
        groups = rng.permutation(groups)
        n = len(groups)
        if n == 1:
            n_val = 0  # a single patient cannot be in both splits
        else:
            n_val = int(round(n * float(val_fraction)))
            n_val = min(max(n_val, 1), n - 1)
        for group in groups[:n_val]:
            assignment[group] = "val"
        for group in groups[n_val:]:
            assignment[group] = "train"

    out = df.copy()
    out["split"] = out[group_col].map(assignment)
    if out["split"].isna().any():
        raise RuntimeError("internal error: some rows were not assigned to a split")
    if not (out["split"] == "val").any():
        raise ValueError(
            "validation split is empty; lower val_fraction or provide more patients"
        )
    return out


def assign_folds(
    df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
    group_col: str = "patient_id",
) -> pd.DataFrame:
    """Add a ``fold`` column (0..n_folds-1) at patient level for cross-validation."""
    if int(n_folds) < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    table, order = _group_table(df, group_col)
    if len(table) < int(n_folds):
        raise ValueError(
            f"cannot build {n_folds} folds from only {len(table)} patients ({group_col})"
        )
    rng = np.random.default_rng(int(seed))

    fold_of: Dict[Any, int] = {}
    for stratum in _strata_order(order):
        groups = table.index[table["stratum"] == stratum].to_numpy()
        if len(groups) == 0:
            continue
        groups = rng.permutation(groups)
        for i, group in enumerate(groups):
            fold_of[group] = i % int(n_folds)

    out = df.copy()
    out["fold"] = out[group_col].map(fold_of).astype(int)
    return out


def check_no_leakage(df_a: pd.DataFrame, df_b: pd.DataFrame, group_col: str = "patient_id") -> None:
    """Raise ``ValueError`` if the two tables share any patient, study, series or slice."""
    for column in LEAKAGE_CHECK_COLUMNS:
        if column == "patient_id" or column == group_col:
            if column not in df_a.columns or column not in df_b.columns:
                raise ValueError(
                    f"leakage check needs column '{column}' in both tables; "
                    "build the manifest and splits with this package"
                )
        elif column not in df_a.columns or column not in df_b.columns:
            continue
        shared = set(df_a[column].dropna()) & set(df_b[column].dropna())
        if shared:
            example = sorted(map(str, shared))[:3]
            raise ValueError(
                f"Data leakage: {len(shared)} value(s) of '{column}' appear in both sets "
                f"(e.g. {example})"
            )


def split_summary(df: pd.DataFrame, split_col: str = "split", group_col: str = "patient_id") -> Dict[str, Any]:
    """Counts and label prevalence per split."""
    result: Dict[str, Any] = {}
    for name, part in df.groupby(split_col, sort=True):
        entry: Dict[str, Any] = {
            "slices": int(len(part)),
            "patients": int(part[group_col].nunique()) if group_col in part.columns else None,
            "studies": int(part["study_instance_uid"].nunique())
            if "study_instance_uid" in part.columns
            else None,
            "positive_slices": {},
            "positive_rate": {},
        }
        for label in LABELS:
            positives = int((part[label] > 0.5).sum()) if label in part.columns else 0
            entry["positive_slices"][label] = positives
            entry["positive_rate"][label] = round(positives / max(len(part), 1), 6)
        result[str(name)] = entry
    return result


def format_summary(summary: Dict[str, Any]) -> str:
    lines = []
    for name, entry in summary.items():
        rates = " ".join(f"{l}={entry['positive_rate'][l]:.3f}" for l in LABELS)
        lines.append(
            f"{name:>5}: {entry['slices']:>7} slices | {entry['patients']} patients | "
            f"{entry['studies']} studies | prevalence {rates}"
        )
    return "\n".join(lines)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# --------------------------------------------------------------------------- CLI

def add_args(parser) -> None:
    parser.add_argument("--manifest", required=True, help="Manifest CSV from the manifest command")
    parser.add_argument("--out-dir", default="data/splits", help="Folder for split CSV files")
    parser.add_argument("--val-fraction", type=float, default=0.15, help="Validation fraction of patients")
    parser.add_argument("--n-folds", type=int, default=0, help="If >= 2, write cross-validation folds instead")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-col",
        default="patient_id",
        help="Column that identifies a patient (default: patient_id from the DICOM header)",
    )


def run(args) -> None:
    from .utils import save_json

    manifest = pd.read_csv(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.n_folds and int(args.n_folds) >= 2:
        folded = assign_folds(manifest, n_folds=int(args.n_folds), seed=args.seed, group_col=args.group_col)
        folds_summary: Dict[str, Any] = {}
        for fold in range(int(args.n_folds)):
            train_df = folded[folded["fold"] != fold].drop(columns=["fold"])
            val_df = folded[folded["fold"] == fold].drop(columns=["fold"])
            check_no_leakage(train_df, val_df, group_col=args.group_col)
            _write_csv(train_df, out_dir / f"fold{fold}_train.csv")
            _write_csv(val_df, out_dir / f"fold{fold}_val.csv")
            folds_summary[f"fold{fold}"] = {
                "train": split_summary(train_df.assign(split="train"), group_col=args.group_col)["train"],
                "val": split_summary(val_df.assign(split="val"), group_col=args.group_col)["val"],
            }
        _write_csv(folded, out_dir / "folds.csv")
        save_json(out_dir / "split_summary.json", {"seed": args.seed, "n_folds": args.n_folds, "folds": folds_summary})
        print(
            f"Wrote {args.n_folds} patient-level folds ({manifest[args.group_col].nunique()} patients) to {out_dir}\n"
            f"Train with e.g.: --train-csv {out_dir}/fold0_train.csv --val-csv {out_dir}/fold0_val.csv"
        )
        return

    split_df = assign_holdout(
        manifest, val_fraction=args.val_fraction, seed=args.seed, group_col=args.group_col
    )
    train_df = split_df[split_df["split"] == "train"].drop(columns=["split"])
    val_df = split_df[split_df["split"] == "val"].drop(columns=["split"])
    check_no_leakage(train_df, val_df, group_col=args.group_col)
    _write_csv(train_df, out_dir / "train.csv")
    _write_csv(val_df, out_dir / "val.csv")
    summary = split_summary(split_df, split_col="split", group_col=args.group_col)
    save_json(
        out_dir / "split_summary.json",
        {
            "seed": args.seed,
            "val_fraction": args.val_fraction,
            "group_col": args.group_col,
            "patient_level": True,
            "splits": summary,
        },
    )
    print("Patient-level split (no patient appears in both sets):")
    print(format_summary(summary))
    print(f"Wrote {out_dir / 'train.csv'} and {out_dir / 'val.csv'}")

"""Tests for the patient-level split logic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsna_ich.labels import LABELS, SUBTYPES
from rsna_ich.splits import (
    assign_folds,
    assign_holdout,
    check_no_leakage,
    split_summary,
)

PATTERNS = [
    (),
    ("subdural",),
    ("intraparenchymal",),
    ("subarachnoid",),
    ("intraventricular",),
    ("epidural",),
    ("subdural", "subarachnoid"),
]


def make_manifest(n_patients: int = 42, slices_per_patient: int = 4) -> pd.DataFrame:
    """Synthetic slice manifest: patients cycle through label patterns."""
    rows = []
    for i in range(n_patients):
        patient = f"PAT-{i:04d}"
        study = f"STU-{i:04d}"
        subtypes = PATTERNS[i % len(PATTERNS)]
        for k in range(slices_per_patient):
            labels = {label: 0.0 for label in LABELS}
            if k == 0 and subtypes:
                for subtype in subtypes:
                    labels[subtype] = 1.0
                labels["any"] = 1.0
            rows.append(
                {
                    "sop_instance_uid": f"{study}-{k}",
                    "path": f"{study}/{k}.dcm",
                    "patient_id": patient,
                    "study_instance_uid": study,
                    "series_instance_uid": f"{study}-SER",
                    **labels,
                }
            )
    return pd.DataFrame(rows)


def test_holdout_is_patient_level():
    df = make_manifest(60)
    split = assign_holdout(df, val_fraction=0.2, seed=42)

    assert set(split["split"]) == {"train", "val"}
    assert len(split) == len(df)
    assert not split["split"].isna().any()

    train = split[split["split"] == "train"]
    val = split[split["split"] == "val"]

    # No patient, study, series or slice is shared between the two splits.
    assert set(train["patient_id"]).isdisjoint(set(val["patient_id"]))
    assert set(train["study_instance_uid"]).isdisjoint(set(val["study_instance_uid"]))
    assert set(train["sop_instance_uid"]).isdisjoint(set(val["sop_instance_uid"]))
    check_no_leakage(train, val)  # must not raise

    # A patient is never split across sets; every patient is assigned.
    assert (split.groupby("patient_id")["split"].nunique() == 1).all()
    assert set(train["patient_id"]) | set(val["patient_id"]) == set(df["patient_id"])

    val_fraction_actual = val["patient_id"].nunique() / df["patient_id"].nunique()
    assert 0.1 <= val_fraction_actual <= 0.35

    # Every subtype has at least one positive slice in both sets (stratification).
    for label in SUBTYPES:
        assert (train[label] > 0.5).any(), label
        assert (val[label] > 0.5).any(), label


def test_holdout_is_deterministic():
    df = make_manifest(30)
    first = assign_holdout(df, val_fraction=0.2, seed=7)["split"].tolist()
    second = assign_holdout(df, val_fraction=0.2, seed=7)["split"].tolist()
    third = assign_holdout(df, val_fraction=0.2, seed=8)["split"].tolist()
    assert first == second
    assert first != third


def test_holdout_with_multiple_studies_per_patient():
    df = make_manifest(20)
    # Give patient 0 a second study that reuses the patient id.
    extra = df[df["patient_id"] == "PAT-0000"].head(2).copy()
    extra["study_instance_uid"] = "STU-EXTRA"
    extra["series_instance_uid"] = "STU-EXTRA-SER"
    extra["sop_instance_uid"] = ["EXTRA-0", "EXTRA-1"]
    df = pd.concat([df, extra], ignore_index=True)

    split = assign_holdout(df, val_fraction=0.25, seed=1)
    patient0 = split[split["patient_id"] == "PAT-0000"]
    assert patient0["split"].nunique() == 1  # both studies stay together


def test_holdout_rejects_bad_inputs():
    df = make_manifest(10)
    with pytest.raises(ValueError):
        assign_holdout(df, val_fraction=1.2)
    with pytest.raises(ValueError):
        assign_holdout(df, val_fraction=0.0)

    tiny = df[df["patient_id"] == "PAT-0000"]
    with pytest.raises(ValueError, match="validation split is empty"):
        assign_holdout(tiny, val_fraction=0.2)

    with pytest.raises(ValueError, match="patient_id"):
        assign_holdout(df.drop(columns=["patient_id"]), val_fraction=0.2)


def test_check_no_leakage_detects_overlap():
    df = make_manifest(10)
    split = assign_holdout(df, val_fraction=0.3, seed=3)
    train = split[split["split"] == "train"]
    val = split[split["split"] == "val"]
    check_no_leakage(train, val)

    # Shared patient (with a new study id) is caught.
    leaked = val.head(1).copy()
    leaked["study_instance_uid"] = "NEW-STUDY"
    leaked["sop_instance_uid"] = "NEW-SLICE"
    leaked["patient_id"] = train["patient_id"].iloc[0]
    with pytest.raises(ValueError, match="leakage"):
        check_no_leakage(train, leaked)

    # Shared study id with a different patient id is caught too.
    leaked2 = val.head(1).copy()
    leaked2["study_instance_uid"] = train["study_instance_uid"].iloc[0]
    leaked2["sop_instance_uid"] = "NEW-SLICE-2"
    leaked2["patient_id"] = "BRAND-NEW-PATIENT"
    with pytest.raises(ValueError, match="leakage"):
        check_no_leakage(train, leaked2)

    # Missing patient identifier is refused.
    with pytest.raises(ValueError, match="patient_id"):
        check_no_leakage(train.drop(columns=["patient_id"]), val)


def test_assign_folds_partitions_patients():
    df = make_manifest(42)
    folded = assign_folds(df, n_folds=5, seed=11)
    assert set(folded["fold"]) == {0, 1, 2, 3, 4}
    assert (folded.groupby("patient_id")["fold"].nunique() == 1).all()
    again = assign_folds(df, n_folds=5, seed=11)
    assert folded["fold"].tolist() == again["fold"].tolist()

    for fold in range(5):
        val = folded[folded["fold"] == fold]
        train = folded[folded["fold"] != fold]
        check_no_leakage(train, val)
        assert set(train["patient_id"]).isdisjoint(set(val["patient_id"]))
        for label in SUBTYPES:
            assert (val[label] > 0.5).any(), (fold, label)

    with pytest.raises(ValueError):
        assign_folds(df, n_folds=1)
    with pytest.raises(ValueError):
        assign_folds(df.head(4), n_folds=5)


def test_split_summary():
    df = make_manifest(14)
    split = assign_holdout(df, val_fraction=0.3, seed=5)
    summary = split_summary(split)
    assert summary["train"]["slices"] + summary["val"]["slices"] == len(df)
    assert summary["train"]["patients"] + summary["val"]["patients"] == 14
    assert summary["train"]["slices"] > summary["val"]["slices"]
    for entry in summary.values():
        assert set(entry["positive_rate"]) == set(LABELS)
        assert all(0.0 <= rate <= 1.0 for rate in entry["positive_rate"].values())

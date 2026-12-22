"""Tests for label parsing, DICOM windowing, header reading and the manifest builder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rsna_ich.dicom_io import apply_window, read_header, read_windowed_image
from rsna_ich.labels import LABELS, load_labels_csv
from rsna_ich.manifest import MANIFEST_COLUMNS, build_manifest


# --------------------------------------------------------------------------- windowing

def test_window_formula():
    hu = np.array([-1024.0, 0.0, 40.0, 80.0, 2000.0])
    brain = apply_window(hu, 40.0, 80.0)
    np.testing.assert_allclose(brain, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-6)
    subdural = apply_window(hu, 80.0, 200.0)
    np.testing.assert_allclose(subdural, [0.0, 0.1, 0.3, 0.5, 1.0], atol=1e-6)
    bone = apply_window(hu, 600.0, 2800.0)
    np.testing.assert_allclose(bone, [0.0, 800 / 2800, 840 / 2800, 880 / 2800, 1.0], atol=1e-6)
    with pytest.raises(ValueError):
        apply_window(hu, 40.0, 0.0)


def test_read_windowed_image_channels(tmp_path, dicom_writer, new_uid):
    hu = np.array([[40.0, -1024.0], [80.0, 2000.0]], dtype=np.float32)
    pixels = (hu - (-1024.0)).astype(np.uint16)  # stored = HU - intercept
    path = dicom_writer(tmp_path / "slice.dcm", pixels, "P1", new_uid(), new_uid(), new_uid())

    image = read_windowed_image(path)
    assert image.shape == (3, 2, 2)
    assert image.dtype == np.float32
    assert image.min() >= 0.0 and image.max() <= 1.0

    np.testing.assert_allclose(image[0], [[0.5, 0.0], [1.0, 1.0]], atol=1e-6)  # brain
    np.testing.assert_allclose(image[1], [[0.3, 0.0], [0.5, 1.0]], atol=1e-6)  # subdural
    np.testing.assert_allclose(image[2], [[840 / 2800, 0.0], [880 / 2800, 1.0]], atol=1e-6)  # bone


def test_rescale_slope_and_monochrome1(tmp_path, dicom_writer, new_uid):
    # HU = stored * slope + intercept = 564 * 2 - 1024 = 104
    pixels = np.full((2, 2), 564, dtype=np.uint16)
    path = dicom_writer(tmp_path / "s.dcm", pixels, "P1", new_uid(), new_uid(), new_uid(), slope=2.0, intercept=-1024.0, monochrome1=True)
    image = read_windowed_image(path)
    np.testing.assert_allclose(image[0], np.full((2, 2), 1.0 - min(max(104 / 80, 0), 1)), atol=1e-6)
    np.testing.assert_allclose(image[2], np.full((2, 2), 1.0 - (104 + 800) / 2800), atol=1e-6)


def test_custom_windows_and_header(tmp_path, dicom_writer, new_uid):
    study, series, sop = new_uid(), new_uid(), new_uid()
    pixels = np.full((2, 2), 1024 + 50, dtype=np.uint16)  # 50 HU
    path = dicom_writer(tmp_path / "x.dcm", pixels, "PAT-9", study, series, sop)
    header = read_header(path)
    assert header == {
        "sop_instance_uid": sop,
        "patient_id": "PAT-9",
        "study_instance_uid": study,
        "series_instance_uid": series,
    }
    image = read_windowed_image(path, windows=((50.0, 100.0), (50.0, 100.0), (50.0, 100.0)))
    assert image.shape == (3, 2, 2)
    np.testing.assert_allclose(image, np.full((3, 2, 2), 0.5), atol=1e-6)


# --------------------------------------------------------------------------- labels

def _write_labels(path: Path) -> Path:
    rows = [
        ("ID_aaa_epidural", 0),
        ("ID_aaa_intraparenchymal", 0),
        ("ID_aaa_intraventricular", 0),
        ("ID_aaa_subarachnoid", 0),
        ("ID_aaa_subdural", 1),
        ("ID_aaa_any", 1),
        ("ID_aaa_subdural", 1),  # duplicate row in the RSNA CSV
        ("1_any_hemorrhage", 1),
        ("1_epidural_hemorrhage", 0),
        ("1_intraparenchymal_hemorrhage", 0),
        ("1_intraventricular_hemorrhage", 0),
        ("1_subarachnoid_hemorrhage", 0),
        ("1_subdural_hemorrhage", 0),
        # inconsistent: a subtype is positive but "any" is 0
        ("ID_bbb_any", 0),
        ("ID_bbb_epidural", 1),
        ("ID_bbb_intraparenchymal", 0),
        ("ID_bbb_intraventricular", 0),
        # missing subtypes are filled with 0
        ("ID_ccc_any", 1),
    ]
    pd.DataFrame(rows, columns=["ID", "Label"]).to_csv(path, index=False)
    return path


def test_load_labels_csv(tmp_path):
    table = load_labels_csv(_write_labels(tmp_path / "stage_2_train.csv"))
    table = table.set_index("sop_instance_uid")
    assert list(table.reset_index().columns) == ["sop_instance_uid", *LABELS]

    assert table.loc["ID_aaa", "any"] == 1.0
    assert table.loc["ID_aaa", "subdural"] == 1.0
    assert table.loc["ID_aaa", "epidural"] == 0.0
    assert table.loc["ID_aaa", "subarachnoid"] == 0.0

    assert table.loc["1", "any"] == 1.0
    assert table.loc["1", ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]].sum() == 0.0

    assert table.loc["ID_bbb", "epidural"] == 1.0
    assert table.loc["ID_bbb", "any"] == 1.0  # repaired
    assert table.attrs["n_repaired"] == 1

    assert table.loc["ID_ccc", "any"] == 1.0
    assert table.loc["ID_ccc", "subdural"] == 0.0
    assert len(table) == 4


def test_load_labels_csv_options(tmp_path):
    path = _write_labels(tmp_path / "labels.csv")
    unrepaired = load_labels_csv(path, repair_any=False).set_index("sop_instance_uid")
    assert unrepaired.loc["ID_bbb", "any"] == 0.0

    bad = tmp_path / "bad.csv"
    pd.DataFrame({"ID": ["ID_x_unknown", "ID_x_any"], "Label": [1, 1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="unknown subtype"):
        load_labels_csv(bad)


# --------------------------------------------------------------------------- manifest

def test_build_manifest_nested_dicoms(tmp_path, dicom_writer, new_uid):
    root = tmp_path / "images"
    # Patient A has two slices in a nested structure; patient B has one slice.
    a_study, a_series = new_uid(), new_uid()
    a1, a2 = new_uid(), new_uid()
    dicom_writer(root / "ID_a" / "ID_s" / f"{a1}.dcm", np.zeros((4, 4), dtype=np.uint16), "PAT-A", a_study, a_series, a1)
    dicom_writer(root / "ID_a" / "ID_s" / f"{a2}.dcm", np.zeros((4, 4), dtype=np.uint16), "PAT-A", a_study, a_series, a2)
    b_study, b_series, b1 = new_uid(), new_uid(), new_uid()
    dicom_writer(root / f"{b1}.dcm", np.zeros((4, 4), dtype=np.uint16), "PAT-B", b_study, b_series, b1)
    # An unlabelled DICOM must be ignored.
    c1 = new_uid()
    dicom_writer(root / f"{c1}.dcm", np.zeros((4, 4), dtype=np.uint16), "PAT-C", new_uid(), new_uid(), c1)

    rows = []
    for sop, subtypes in ((a1, ("subdural",)), (a2, ()), (b1, ("epidural",))):
        for label in LABELS:
            rows.append((f"{sop}_{label}", int(label in subtypes)))
    labels_csv = tmp_path / "stage_2_train.csv"
    pd.DataFrame(rows, columns=["ID", "Label"]).to_csv(labels_csv, index=False)

    manifest, summary = build_manifest(root, labels_csv, out_csv=tmp_path / "manifest.csv", workers=0)

    assert list(manifest.columns) == MANIFEST_COLUMNS
    assert len(manifest) == 3
    assert summary["dicom_files"] == 4
    assert summary["matched_images"] == 3
    assert summary["dicom_files_without_label"] == 1
    assert summary["patients"] == 2
    assert summary["studies"] == 2
    assert summary["positive_slices"]["any"] == 2
    assert summary["positive_slices"]["subdural"] == 1
    assert summary["positive_slices"]["epidural"] == 1
    assert summary["positive_slices"]["intraventricular"] == 0

    by_sop = manifest.set_index("sop_instance_uid")
    assert by_sop.loc[a1, "patient_id"] == "PAT-A"
    assert by_sop.loc[a1, "path"] == f"ID_a/ID_s/{a1}.dcm"
    assert by_sop.loc[a1, "subdural"] == 1.0
    assert by_sop.loc[a2, "any"] == 0.0
    assert by_sop.loc[b1, "epidural"] == 1.0
    assert (tmp_path / "manifest.csv").is_file()


def test_build_manifest_empty_folder(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    labels_csv = tmp_path / "labels.csv"
    pd.DataFrame({"ID": ["a_any"], "Label": [1]}).to_csv(labels_csv, index=False)
    with pytest.raises(FileNotFoundError):
        build_manifest(root, labels_csv, workers=0)

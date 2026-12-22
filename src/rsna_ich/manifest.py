"""Build the slice manifest: DICOM header identifiers + labels.

The RSNA challenge ships labels in ``stage_2_train.csv`` and the images as
DICOM files whose names are the anonymised SOPInstanceUIDs.  This module walks
the DICOM folder (flat or nested), reads ``PatientID``, ``StudyInstanceUID``,
``SeriesInstanceUID`` and ``SOPInstanceUID`` from every header, and joins them
with the labels.

Output columns::

    sop_instance_uid, path, patient_id, study_instance_uid, series_instance_uid,
    any, epidural, intraparenchymal, intraventricular, subarachnoid, subdural

``path`` is relative to ``image_root`` so the manifest can be moved between
machines; pass ``--image-root`` when training.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .dicom_io import read_header
from .labels import LABELS, load_labels_csv

HELP = "Join DICOM headers (patient, study, series) with labels into a manifest CSV"

MANIFEST_COLUMNS = [
    "sop_instance_uid",
    "path",
    "patient_id",
    "study_instance_uid",
    "series_instance_uid",
    *LABELS,
]


def find_dicoms(image_root: Path) -> List[Path]:
    """Return all DICOM files below ``image_root`` (recursive, case-insensitive)."""
    root = Path(image_root)
    if not root.is_dir():
        raise NotADirectoryError(f"DICOM folder not found: {root}")
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".dcm"
    )
    return files


def _read_one(args: Tuple[str, str]) -> Dict[str, Any]:
    """Worker: read one header and return a flat dict. Errors are recorded, not raised."""
    path_str, root_str = args
    try:
        header = read_header(Path(path_str))
    except Exception as exc:  # noqa: BLE001 - keep going, report at the end
        return {"path": Path(path_str).relative_to(root_str).as_posix(), "error": repr(exc)}
    return {"path": Path(path_str).relative_to(root_str).as_posix(), **header}


def _collect_headers(image_root: Path, files: List[Path], workers: int) -> Tuple[pd.DataFrame, int]:
    tasks = [(str(p), str(image_root)) for p in files]
    rows: List[Dict[str, Any]] = []
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(_read_one, tasks, chunksize=500):
                rows.append(row)
    else:
        for task in tasks:
            rows.append(_read_one(task))

    header_df = pd.DataFrame(rows)
    errors = int(header_df["error"].notna().sum()) if "error" in header_df.columns else 0
    if errors:
        header_df = header_df[header_df["error"].isna()].drop(columns=["error"])
    return header_df, errors


def build_manifest(
    image_root: Path,
    labels_csv: Path,
    out_csv: Optional[Path] = None,
    workers: int = 0,
    repair_any: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Scan DICOMs, join labels and (optionally) write ``out_csv``.

    Returns the manifest DataFrame and a summary dict.
    """
    image_root = Path(image_root)
    labels = load_labels_csv(labels_csv, repair_any=repair_any)
    files = find_dicoms(image_root)
    if not files:
        raise FileNotFoundError(f"No .dcm files found under {image_root}")

    headers, header_errors = _collect_headers(image_root, files, workers)

    for column in ("sop_instance_uid", "patient_id", "study_instance_uid", "series_instance_uid"):
        if column not in headers.columns:
            headers[column] = ""
        headers[column] = headers[column].fillna("").astype(str).str.strip()

    # Some de-identified files may miss PatientID; fall back to the study, then the slice.
    headers["patient_id"] = headers["patient_id"].mask(headers["patient_id"] == "", headers["study_instance_uid"])
    headers["patient_id"] = headers["patient_id"].mask(headers["patient_id"] == "", headers["sop_instance_uid"])
    headers = headers.drop_duplicates(subset=["sop_instance_uid"], keep="first")

    manifest = headers.merge(labels, on="sop_instance_uid", how="inner")
    manifest = manifest[MANIFEST_COLUMNS].sort_values("sop_instance_uid").reset_index(drop=True)

    summary: Dict[str, Any] = {
        "dicom_files": len(files),
        "unreadable_files": header_errors,
        "labelled_images": int(len(labels)),
        "matched_images": int(len(manifest)),
        "dicom_files_without_label": int(len(files) - header_errors - len(manifest)),
        "labels_without_dicom": int(len(labels) - len(manifest)),
        "label_rows_repaired_any": int(labels.attrs.get("n_repaired", 0)),
        "patients": int(manifest["patient_id"].nunique()),
        "studies": int(manifest["study_instance_uid"].nunique()),
        "series": int(manifest["series_instance_uid"].nunique()),
        "positive_slices": {label: int((manifest[label] > 0.5).sum()) for label in LABELS},
    }

    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(out_csv, index=False)
        summary["manifest_csv"] = str(out_csv)

    return manifest, summary


# --------------------------------------------------------------------------- CLI

def add_args(parser) -> None:
    parser.add_argument("--image-root", required=True, help="Folder with the training DICOM files")
    parser.add_argument("--labels-csv", required=True, help="Path to stage_2_train.csv")
    parser.add_argument("--out-csv", default="data/manifest.csv", help="Where to write the manifest")
    parser.add_argument("--workers", type=int, default=4, help="Reader processes (0 or 1 = single process)")
    parser.add_argument("--no-repair-any", action="store_true", help="Do not enforce any >= max(subtypes)")


def run(args) -> None:
    manifest, summary = build_manifest(
        Path(args.image_root),
        Path(args.labels_csv),
        Path(args.out_csv),
        workers=args.workers,
        repair_any=not args.no_repair_any,
    )
    print("Manifest summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"Wrote {len(manifest)} rows to {args.out_csv}")

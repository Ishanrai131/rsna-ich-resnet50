"""Shared pytest fixtures: a tiny helper that writes valid DICOM slices."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

# Allow running pytest without installing the package.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pydicom.dataset import FileDataset, FileMetaDataset  # noqa: E402
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid  # noqa: E402


def write_dicom(
    path: Path,
    pixels: np.ndarray,
    patient_id: str,
    study_uid: str,
    series_uid: str,
    sop_uid: str,
    slope: float = 1.0,
    intercept: float = -1024.0,
    monochrome1: bool = False,
    photometric: Optional[str] = None,
) -> Path:
    """Write one CT slice. ``stored = HU / slope`` so HU = stored * slope + intercept."""
    path = Path(path)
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
    ds.RescaleSlope = slope
    ds.RescaleIntercept = intercept
    if photometric is None:
        photometric = "MONOCHROME1" if monochrome1 else "MONOCHROME2"
    ds.PhotometricInterpretation = photometric
    ds.SamplesPerPixel = 1
    ds.Rows, ds.Columns = int(pixels.shape[0]), int(pixels.shape[1])
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    try:
        ds.save_as(str(path), enforce_file_format=True)
    except TypeError:  # pydicom 2.x
        ds.save_as(str(path), write_like_original=False)
    return path


@pytest.fixture
def dicom_writer():
    return write_dicom


@pytest.fixture
def new_uid():
    """Factory: call it to get a fresh DICOM UID."""
    return generate_uid

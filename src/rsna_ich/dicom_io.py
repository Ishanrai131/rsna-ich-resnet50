"""DICOM reading and CT windowing.

Each slice is converted from stored pixel values to Hounsfield Units (HU) and
then shown through three standard head-CT windows, one per image channel:

* brain window    (center 40 HU,  width 80 HU)   - brain tissue
* subdural window (center 80 HU,  width 200 HU)  - blood near the skull
* bone window     (center 600 HU, width 2800 HU) - skull fractures, bone

Every window is clipped and scaled to ``[0, 1]``.  Stacking the three windows
gives a 3-channel image that can go straight into an ImageNet-pretrained
ResNet-50.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pydicom

# RSNA anonymised identifiers (e.g. "ID_000012eaf") are not numeric DICOM UIDs.
# pydicom warns on every read; the values are used as opaque strings, so silence it.
warnings.filterwarnings("ignore", message="Invalid value for VR UI", category=UserWarning)

Window = Tuple[float, float]  # (center HU, width HU)

WINDOW_NAMES = ("brain", "subdural", "bone")
DEFAULT_WINDOWS: Tuple[Window, ...] = (
    (40.0, 80.0),
    (80.0, 200.0),
    (600.0, 2800.0),
)

# Only these tags are needed to build the manifest.  Reading headers without
# pixel data is fast enough for ~750k slices on a multi-core machine.
_HEADER_TAGS = ["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID"]


def read_header(path: Path) -> Dict[str, str]:
    """Read the identifiers of one DICOM file without loading pixel data."""
    ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=_HEADER_TAGS)

    sop = str(getattr(ds, "SOPInstanceUID", "") or "").strip()
    if not sop:
        sop = Path(path).stem

    return {
        "sop_instance_uid": sop,
        "patient_id": str(getattr(ds, "PatientID", "") or "").strip(),
        "study_instance_uid": str(getattr(ds, "StudyInstanceUID", "") or "").strip(),
        "series_instance_uid": str(getattr(ds, "SeriesInstanceUID", "") or "").strip(),
    }


def apply_window(hu: np.ndarray, center: float, width: float) -> np.ndarray:
    """Map Hounsfield Units to ``[0, 1]`` with a linear CT window."""
    if width <= 0:
        raise ValueError(f"window width must be positive, got {width}")
    lower = float(center) - float(width) / 2.0
    return np.clip((hu - lower) / float(width), 0.0, 1.0)


def _first_float(value, default: float) -> float:
    """Extract a float from a scalar or pydicom MultiValue tag."""
    if value is None or value == "":
        return float(default)
    if isinstance(value, (list, tuple)) or (hasattr(value, "__getitem__") and not isinstance(value, (str, bytes))):
        if len(value) == 0:
            return float(default)
        value = value[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def read_windowed_image(
    path: Path,
    windows: Sequence[Window] = DEFAULT_WINDOWS,
) -> np.ndarray:
    """Load one DICOM slice as a float32 array ``[C, H, W]`` in ``[0, 1]``.

    Parameters
    ----------
    path:
        DICOM file.
    windows:
        One ``(center, width)`` pair per output channel.
    """
    ds = pydicom.dcmread(str(path))
    try:
        pixels = ds.pixel_array
    except RuntimeError as exc:
        raise RuntimeError(
            f"{path}: failed to decode pixel data ({exc}). "
            "If the DICOM is compressed (e.g. JPEG Lossless), install optional decoders: "
            "pip install 'rsna-ich-resnet50[dicom]'"
        ) from exc
    if pixels.ndim == 3:  # multi-frame file: use the first frame
        pixels = pixels[0]
    if pixels.ndim != 2:
        raise ValueError(f"{path}: expected a 2D single-frame slice, got shape {pixels.shape}")

    slope = _first_float(getattr(ds, "RescaleSlope", None), 1.0)
    if slope == 0.0:
        slope = 1.0
    intercept = _first_float(getattr(ds, "RescaleIntercept", None), 0.0)
    hu = pixels.astype(np.float32) * slope + intercept

    inverted = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip().upper() == "MONOCHROME1"

    channels = []
    for center, width in windows:
        channel = apply_window(hu, center, width)
        if inverted:
            channel = 1.0 - channel
        channels.append(channel)
    return np.stack(channels, axis=0).astype(np.float32)

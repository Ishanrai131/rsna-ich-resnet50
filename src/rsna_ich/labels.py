"""Label definitions and parsing of the RSNA ``stage_2_train.csv`` file.

The RSNA challenge file has one row per (image, label) pair::

    ID,Label
    ID_000012eaf_epidural,0
    ID_000012eaf_intraparenchymal,0
    ...
    ID_000012eaf_any,1

``ID`` is ``<SOPInstanceUID>_<subtype>`` (older stage-1 files use
``<id>_<subtype>_hemorrhage``).  This module pivots the long table into one
row per slice with six binary columns.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

# Order matters: it is the column order of every manifest, prediction and
# metric file, and the order of the six model outputs.
LABELS = (
    "any",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
)
SUBTYPES = LABELS[1:]
NUM_LABELS = len(LABELS)

_SUBTYPE_SUFFIX = re.compile(r"_hemorrhage$")


def normalise_subtype(name: str) -> str:
    """Turn a label suffix from the CSV into one of :data:`LABELS` (or ``""``)."""
    key = str(name).strip().lower()
    key = _SUBTYPE_SUFFIX.sub("", key)
    return key if key in LABELS else ""


def load_labels_csv(
    labels_csv: Union[str, Path],
    repair_any: bool = True,
) -> pd.DataFrame:
    """Parse ``stage_2_train.csv`` into one row per slice.

    Parameters
    ----------
    labels_csv:
        Path to the long-format CSV with columns ``ID`` and ``Label``.
    repair_any:
        The challenge defines ``any`` as true whenever a subtype is true.  If
        a subtype is positive and ``any`` is not, ``any`` is set to the largest
        subtype label.  Inconsistent rows are counted in the ``n_repaired``
        attribute of the returned DataFrame.

    Returns
    -------
    pandas.DataFrame
        Columns: ``sop_instance_uid`` and the six label columns (float32 in
        ``[0, 1]``).
    """
    raw = pd.read_csv(labels_csv, dtype={"ID": str, "Label": str})
    # Be tolerant about column case.
    rename = {c: c.strip().upper() for c in raw.columns}
    raw = raw.rename(columns=rename)
    if "ID" not in raw.columns or "LABEL" not in raw.columns:
        raise ValueError(
            f"{labels_csv}: expected columns 'ID' and 'Label', found {list(raw.columns)}"
        )
    raw = raw[["ID", "LABEL"]].dropna()
    raw["ID"] = raw["ID"].astype(str).str.strip()
    raw["LABEL"] = pd.to_numeric(raw["LABEL"], errors="coerce")
    raw = raw.dropna(subset=["LABEL"])

    # Stage-1 files append "_hemorrhage" to the subtype (e.g. ``1_any_hemorrhage``);
    # remove it first so the last underscore always separates the subtype.
    ids = raw["ID"].str.strip().str.replace(r"_hemorrhage$", "", regex=True)
    parts = ids.str.rsplit("_", n=1, expand=True)
    if parts.shape[1] != 2:
        raise ValueError(f"{labels_csv}: could not split IDs into <image>_<subtype>")
    raw = raw.assign(image_id=parts[0], subtype=parts[1].map(normalise_subtype))
    unknown = raw.loc[raw["subtype"] == "", "ID"]
    if len(unknown):
        raise ValueError(
            f"{labels_csv}: {len(unknown)} rows have an unknown subtype, e.g. {unknown.iloc[0]!r}"
        )
    raw = raw[raw["image_id"].notna() & (raw["image_id"] != "")]

    # The RSNA CSV contains a few duplicated (image, subtype) rows; keep the first.
    raw = raw.drop_duplicates(subset=["image_id", "subtype"], keep="first")

    table = raw.pivot(index="image_id", columns="subtype", values="LABEL")
    for label in LABELS:
        if label not in table.columns:
            table[label] = 0.0
    table = table[list(LABELS)].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    table = table.clip(0.0, 1.0).astype(np.float32)

    n_repaired = 0
    if repair_any:
        subtype_max = table[list(SUBTYPES)].max(axis=1)
        inconsistent = (subtype_max > table["any"]) & (subtype_max > 0.5)
        n_repaired = int(inconsistent.sum())
        table.loc[inconsistent, "any"] = subtype_max[inconsistent]

    table = table.reset_index().rename(columns={"image_id": "sop_instance_uid"})
    table.attrs["n_repaired"] = n_repaired
    return table

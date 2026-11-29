"""Read the supplied XLSX as data, validate provenance, and freeze date splits."""

from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

TARGETS = ["behaviour", "circuit"]
LABELS = {"behaviour": ["CC", "CP", "CZ"], "circuit": ["R", "L", "C", "RL", "RC", "LC", "RLC"]}
INPUTS = ["Vrms", "Irms", "P", "Q1", "S", "PF", "phi_deg", "Zmag", "THD_V", "THD_I",
          *[f"{name}_L{level}" for level in (0, 1, 3) for name in ("V", "I", "P")]]
DUPLICATES = {"V_L2": "Vrms", "I_L2": "Irms", "P_L2": "P"}
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_sheet(path, name):
    """Read scalar XLSX cells without evaluating formulas or following links."""
    with ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relations = {r.get("Id"): r.get("Target") for r in
                     ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        sheets = {s.get("name"): s.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
                  for s in workbook.find("m:sheets", NS)}
        if name not in sheets:
            raise ValueError(f"Missing worksheet: {name}")
        target = relations[sheets[name]]
        member = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ["".join(s.itertext()) for s in
                      ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("m:si", NS)]
        records = []
        for row in ET.fromstring(archive.read(member)).findall("m:sheetData/m:row", NS):
            values = {}
            for cell in row:
                if cell.find("m:f", NS) is not None:
                    raise ValueError(f"Unexpected formula in data worksheet {name}")
                letters = "".join(c for c in cell.get("r") if c.isalpha())
                index = 0
                for letter in letters:
                    index = index * 26 + ord(letter) - ord("A") + 1
                value = cell.find("m:v", NS)
                value = value.text if value is not None else None
                if cell.get("t") == "inlineStr":
                    value = "".join(cell.find("m:is", NS).itertext())
                elif cell.get("t") == "s":
                    value = shared[int(value)]
                elif value is not None and cell.get("t") not in ("str", "e"):
                    value = float(value)
                values[index - 1] = value
            records.append(values)
    header = [records[0].get(i) for i in range(max(records[0]) + 1)]
    if len(set(header)) != len(header) or None in header:
        raise ValueError("Invalid or duplicate column headers")
    return pd.DataFrame([[row.get(i) for i in range(len(header))] for row in records[1:]], columns=header)


def make_splits(frame, test_days=7, folds=4):
    days = pd.DatetimeIndex(sorted(frame.timestamp.dt.normalize().unique()))
    if len(days) < test_days + 2 * folds + 2:
        raise ValueError("Insufficient distinct dates for the declared split")
    development_days, heldout_days = days[:-test_days], days[-test_days:]
    partition = np.where(frame.timestamp.dt.normalize().isin(heldout_days), "test", "development")
    splits = frame[["sample_id", "timestamp"]].copy()
    splits["partition"] = partition
    splits["validation_fold"] = -1
    cv = []
    for fold, (train_days, valid_days) in enumerate(TimeSeriesSplit(n_splits=folds).split(development_days)):
        train = np.flatnonzero(frame.timestamp.dt.normalize().isin(development_days[train_days]))
        valid = np.flatnonzero(frame.timestamp.dt.normalize().isin(development_days[valid_days]))
        if frame.iloc[train].timestamp.max() >= frame.iloc[valid].timestamp.min():
            raise AssertionError("Validation is not strictly later than training")
        splits.loc[valid, "validation_fold"] = fold
        cv.append((train, valid))
    return splits, cv


def load_dataset(path):
    frame = read_sheet(path, "Dataset_with_timestamp")
    source = read_sheet(path, "Source link")
    required = ["sample_id", *TARGETS, *INPUTS, *DUPLICATES, "timestamp", "hour_of_day"]
    if set(frame.columns) != set(required) or frame[required].isna().any().any():
        raise ValueError("Unexpected schema or missing source data")
    if frame.sample_id.duplicated().any() or source.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs")
    if set(frame.sample_id) != set(source.sample_id):
        raise ValueError("Data and source sample IDs differ")
    frame["timestamp"] = pd.Timestamp("1899-12-30") + pd.to_timedelta(frame.timestamp, unit="D")
    # Excel's floating-point serial can differ by microseconds from the minute.
    rounded = frame.timestamp.dt.round("min")
    if (frame.timestamp - rounded).abs().max() > pd.Timedelta(milliseconds=1):
        raise ValueError("Timestamp is not on the documented minute grid")
    frame["timestamp"] = rounded
    source = source.set_index("sample_id").loc[frame.sample_id].reset_index()
    provenance_time = pd.to_datetime(source.IITK_timestamp, format="%d-%m-%Y %H:%M")
    if not frame.timestamp.equals(provenance_time):
        raise ValueError("Dataset timestamps disagree with Source link")
    if source.duplicated(["IITK_timestamp", "IITK_column"]).any():
        raise ValueError("A source reading was reused")
    if not set(source.condition) <= {"normal", "tough"} or source.condition.isna().any():
        raise ValueError("Unexpected condition metadata")
    for target, labels in LABELS.items():
        if set(frame[target]) != set(labels):
            raise ValueError(f"Unexpected {target} labels")
    numeric = frame[[*INPUTS, *DUPLICATES]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Nonfinite electrical measurements")
    for duplicate, canonical in DUPLICATES.items():
        if not frame[duplicate].equals(frame[canonical]):
            raise ValueError(f"Expected duplicate column differs: {duplicate}")
    if frame.duplicated(INPUTS).any():
        raise ValueError("Duplicate electrical inputs require a grouped split")
    expected_hour = frame.timestamp.dt.hour + frame.timestamp.dt.minute / 60
    if not np.allclose(frame.hour_of_day, expected_hour, atol=.000051, rtol=0):
        raise ValueError("hour_of_day disagrees with timestamp")
    frame["condition"] = source.condition.to_numpy()
    splits, cv = make_splits(frame)
    development = splits.partition.eq("development")
    # Freeze class coverage before any model is fitted.
    for train, valid in [*cv, (np.flatnonzero(development), np.flatnonzero(~development))]:
        for target, labels in LABELS.items():
            for rows in (train, valid):
                if set(frame.iloc[rows][target]) != set(labels):
                    raise ValueError(f"A partition lacks a {target} class")
    audit = {
        "source_sha256": fingerprint(path), "rows": len(frame), "simulation": True,
        "targets": LABELS, "input_columns": INPUTS, "exact_duplicate_columns_excluded": DUPLICATES,
        "missing_measurements": 0, "duplicate_input_rows": 0, "reused_source_readings": 0,
        "date_start": str(frame.timestamp.min()), "date_end": str(frame.timestamp.max()),
        "development_rows": int(development.sum()), "test_rows": int((~development).sum()),
        "test_date_start": str(frame.loc[~development, "timestamp"].min()),
        "test_date_end": str(frame.loc[~development, "timestamp"].max()),
        "condition_counts": frame.condition.value_counts().to_dict(),
        "target_counts": {name: frame[name].value_counts().to_dict() for name in TARGETS},
        "cv": [{"fold": i, "train_rows": len(tr), "validation_rows": len(va),
                "train_end": str(frame.iloc[tr].timestamp.max()),
                "validation_start": str(frame.iloc[va].timestamp.min()),
                "validation_end": str(frame.iloc[va].timestamp.max())} for i, (tr, va) in enumerate(cv)],
        "excluded_metadata": ["sample_id", *TARGETS, "timestamp", "hour_of_day", "Source link fields", "condition"],
    }
    return frame, splits, cv, audit

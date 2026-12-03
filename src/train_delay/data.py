"""Loading and validating the running-record table.

The column meanings are documented in ``data/schema.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "NEXT_DELAY"

# Identifier columns. They are kept in the file but never used as model inputs:
# they identify a specific train run rather than describe conditions.
ID_COLUMNS = ["TRAIN_NUMBER", "ID_TRAIN_DEF", "SERIAL_NUMBER"]

NUMERIC_COLUMNS = ["CURRENT_DISTANCE", "MONTH", "WEEKDAY", "DELAY_TIME", "ALWNC", "DISTANCE"]
CATEGORICAL_COLUMNS = ["TRAIN_TYPE", "SECTION"]

INPUT_COLUMNS = ID_COLUMNS + ["TRAIN_TYPE", "SECTION"] + NUMERIC_COLUMNS
# Column order of the original CSV files.
ALL_COLUMNS = [
    "TRAIN_NUMBER",
    "ID_TRAIN_DEF",
    "TRAIN_TYPE",
    "SERIAL_NUMBER",
    "SECTION",
    "CURRENT_DISTANCE",
    "MONTH",
    "WEEKDAY",
    "DELAY_TIME",
    "ALWNC",
    "DISTANCE",
    TARGET,
]

# (low, high) sanity ranges, inclusive. Rows outside them are reported, not dropped.
VALUE_RANGES = {
    "MONTH": (1, 12),
    "WEEKDAY": (1, 7),
    "DISTANCE": (0, 5000),
    "CURRENT_DISTANCE": (0, 5000),
}


class SchemaError(ValueError):
    """Raised when the input table does not match the expected schema."""


def validate(df: pd.DataFrame, require_target: bool = True) -> list[str]:
    """Check columns and dtypes. Returns warnings about suspicious values.

    Raises SchemaError for problems that make the table unusable.
    """
    required = INPUT_COLUMNS + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {', '.join(missing)}")

    non_numeric = [
        c
        for c in NUMERIC_COLUMNS + ([TARGET] if require_target else [])
        if not pd.api.types.is_numeric_dtype(df[c])
    ]
    if non_numeric:
        raise SchemaError(f"columns must be numeric: {', '.join(non_numeric)}")

    warnings: list[str] = []
    for col, (low, high) in VALUE_RANGES.items():
        bad = int((~df[col].between(low, high) & df[col].notna()).sum())
        if bad:
            warnings.append(f"{col}: {bad} values outside [{low}, {high}]")
    for col in NUMERIC_COLUMNS + ([TARGET] if require_target else []):
        n_missing = int(df[col].isna().sum())
        if n_missing:
            warnings.append(f"{col}: {n_missing} missing values (will be imputed)")
        if np.isinf(df[col].to_numpy(dtype=float, na_value=np.nan)).any():
            warnings.append(f"{col}: contains infinite values (treated as missing)")
    if require_target and df[TARGET].isna().any():
        raise SchemaError(f"{TARGET} contains missing values; drop those rows first")
    return warnings


def load(path: str | Path, require_target: bool = True) -> pd.DataFrame:
    """Read a CSV and validate it."""
    df = pd.read_csv(path)
    for message in validate(df, require_target=require_target):
        print(f"warning: {message}")
    return df

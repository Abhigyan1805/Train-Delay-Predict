"""Feature engineering.

``FeatureBuilder`` learns everything it needs from the training split (median
imputation values, the SECTION label mapping, the TRAIN_TYPE categories) and
applies exactly the same transformation to new data, so the training and
prediction columns always line up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from train_delay.data import NUMERIC_COLUMNS

# DELAY_TIME (minutes) -> severity bucket: <=5, 6-15, 16-30, >30
SEVERITY_BINS = [-np.inf, 5, 15, 30, np.inf]

# Width of a delay class for the first-stage classifier, and the highest class.
CLASS_WIDTH = 5
MAX_CLASS = 12  # 13 classes: <=5, 6-10, ..., >= 56


def delay_class(delay: pd.Series | np.ndarray) -> np.ndarray:
    """Bucket a delay in minutes into 5-minute classes 0..12 (class 0 is <= 5 min)."""
    delay = np.asarray(delay, dtype=float)
    cls = np.ceil((delay - CLASS_WIDTH) / CLASS_WIDTH)
    return np.clip(cls, 0, MAX_CLASS).astype(int)


class FeatureBuilder:
    """Turn the raw table into the model matrix."""

    def __init__(self) -> None:
        self.medians_: dict[str, float] = {}
        self.section_codes_: dict[str, int] = {}
        self.train_types_: list[str] = []
        self.columns_: list[str] = []

    def fit(self, df: pd.DataFrame) -> FeatureBuilder:
        base = self._clean_numeric(df)
        self.medians_ = {c: float(base[c].median()) for c in NUMERIC_COLUMNS}
        derived = self._derive(base.fillna(self.medians_))
        self.medians_["DELAY_RATE"] = float(derived["DELAY_RATE"].median())
        self.medians_["SPEED"] = float(derived["SPEED"].median())
        self.section_codes_ = {
            s: i for i, s in enumerate(sorted(df["SECTION"].astype(str).unique()))
        }
        self.train_types_ = sorted(df["TRAIN_TYPE"].astype(str).unique())
        self.columns_ = list(self._transform(df).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.columns_:
            raise RuntimeError("FeatureBuilder is not fitted")
        return self._transform(df)[self.columns_]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @staticmethod
    def _clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
        return df[NUMERIC_COLUMNS].astype(float).replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def _derive(x: pd.DataFrame) -> pd.DataFrame:
        """Add the engineered columns (DELAY_RATE and SPEED may contain NaN)."""
        x = x.copy()
        x["DELAY_RATE"] = x["DELAY_TIME"] / x["DISTANCE"].replace(0, np.nan)
        x["SPEED"] = x["DISTANCE"] / x["ALWNC"].replace(0, np.nan)
        x["IS_WEEKEND"] = x["WEEKDAY"].isin([6, 7]).astype(int)
        x["DELAY_SEVERITY"] = pd.cut(x["DELAY_TIME"], bins=SEVERITY_BINS, labels=False).astype(int)
        return x

    def _transform(self, df: pd.DataFrame) -> pd.DataFrame:
        x = self._clean_numeric(df).fillna(self.medians_)
        x = self._derive(x).replace([np.inf, -np.inf], np.nan)
        x["DELAY_RATE"] = x["DELAY_RATE"].fillna(self.medians_["DELAY_RATE"])
        x["SPEED"] = x["SPEED"].fillna(self.medians_["SPEED"])

        # SECTION is label-encoded; sections not seen in training become -1.
        x["SECTION"] = df["SECTION"].astype(str).map(self.section_codes_).fillna(-1).astype(int)

        # TRAIN_TYPE is one-hot encoded against the categories seen in training.
        kinds = df["TRAIN_TYPE"].astype(str)
        for kind in self.train_types_:
            x[f"TRAIN_TYPE_{kind}"] = (kinds == kind).astype(int)
        return x

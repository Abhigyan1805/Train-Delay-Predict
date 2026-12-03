"""Applying a saved model to new data."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from train_delay.data import ID_COLUMNS, TARGET, load


def save_bundle(builder, model, path: str | Path) -> None:
    joblib.dump({"builder": builder, "model": model}, path)


def load_bundle(path: str | Path):
    bundle = joblib.load(path)
    return bundle["builder"], bundle["model"]


def predict_file(model_path: str | Path, csv_path: str | Path) -> pd.DataFrame:
    """Predict NEXT_DELAY for every row of ``csv_path``.

    NEXT_DELAY may be absent; if it is present it is carried through so the
    caller can score the predictions.
    """
    builder, model = load_bundle(model_path)
    df = load(csv_path, require_target=False)
    pred = model.predict(builder.transform(df))
    out = df[[c for c in ID_COLUMNS if c in df.columns]].copy()
    if TARGET in df.columns:
        out[TARGET] = df[TARGET]
    out["PREDICTED_NEXT_DELAY"] = pred
    return out

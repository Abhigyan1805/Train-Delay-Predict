"""Train and compare the models on a train/test split."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from train_delay import plots
from train_delay.data import load
from train_delay.evaluate import format_table, regression_metrics
from train_delay.features import FeatureBuilder
from train_delay.models import FINAL_MODEL, SEED, build_models
from train_delay.predict import save_bundle

TEST_SIZE = 0.2


def run(
    data_path: str | Path,
    out_dir: str | Path = "reports",
    model_path: str | Path | None = "models/model.joblib",
    n_jobs: int = 2,
    max_rows: int | None = None,
) -> dict[str, dict[str, float]]:
    """Fit every model, score on the held-out 20%, write metrics and plots.

    The split is a plain random 80/20 split (seed 42), as in the original work.
    """
    out_dir = Path(out_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    df = load(data_path)
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=SEED)
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=SEED)

    builder = FeatureBuilder()
    X_train = builder.fit_transform(train_df)
    y_train = train_df["NEXT_DELAY"]
    X_test = builder.transform(test_df)
    y_test = test_df["NEXT_DELAY"]
    print(f"train rows: {len(X_train)}, test rows: {len(X_test)}, features: {X_train.shape[1]}")

    results: dict[str, dict[str, float]] = {}
    fitted = {}
    for name, model in build_models(n_jobs=n_jobs).items():
        start = time.time()
        model.fit(X_train, y_train)
        fitted[name] = model
        results[name] = regression_metrics(y_test, model.predict(X_test))
        print(f"{name}: MAE {results[name]['mae']:.2f}  ({time.time() - start:.0f}s)")

    final = fitted[FINAL_MODEL]
    pred = final.predict(X_test)
    (out_dir / "metrics.json").write_text(
        json.dumps({"n_train": len(X_train), "n_test": len(X_test), "models": results}, indent=2)
    )
    (out_dir / "metrics.md").write_text(format_table(results) + "\n")
    importance = pd.Series(final.feature_importances_, index=final.feature_names_)
    importance.sort_values(ascending=False).to_csv(
        out_dir / "feature_importance.csv", index_label="feature", header=["importance"]
    )
    plots.feature_importance(
        list(importance.index),
        importance.to_numpy(),
        out_dir / "figures" / "feature_importance.png",
    )
    plots.error_distribution(y_test, pred, out_dir / "figures" / "error_distribution.png")

    if model_path:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        save_bundle(builder, final, model_path)
    print(format_table(results))
    return results

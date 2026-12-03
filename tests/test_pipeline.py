import numpy as np
import pandas as pd
import pytest

from train_delay import synthetic
from train_delay.data import SchemaError, validate
from train_delay.evaluate import regression_metrics
from train_delay.features import FeatureBuilder, delay_class
from train_delay.models import PersistenceBaseline, TwoStageXGB


@pytest.fixture(scope="module")
def df():
    return synthetic.generate(300, seed=1)


def test_synthetic_has_schema_and_validates(df):
    assert validate(df) == [] or all("outside" in w or "missing" in w for w in validate(df))
    assert len(df) == 300


def test_validate_rejects_missing_column(df):
    with pytest.raises(SchemaError, match="DISTANCE"):
        validate(df.drop(columns="DISTANCE"))


def test_validate_rejects_non_numeric(df):
    bad = df.copy()
    bad["DELAY_TIME"] = "x"
    with pytest.raises(SchemaError):
        validate(bad)


def test_delay_class_bins():
    assert list(delay_class([-30, 0, 5, 6, 10, 11, 56, 500])) == [0, 0, 0, 1, 1, 2, 11, 12]


def test_feature_builder_columns_stable_and_handles_unseen(df):
    builder = FeatureBuilder().fit(df)
    X = builder.transform(df)
    assert not X.isna().any().any()
    assert not any(c in X.columns for c in ("TRAIN_NUMBER", "ID_TRAIN_DEF", "NEXT_DELAY"))

    new = df.head(5).copy()
    new["SECTION"] = "ZZZ-YYY"
    new["TRAIN_TYPE"] = "NEW"
    new.loc[new.index[0], "DISTANCE"] = 0  # division by zero in DELAY_RATE
    X_new = builder.transform(new)
    assert list(X_new.columns) == list(X.columns)
    assert (X_new["SECTION"] == -1).all()
    assert np.isfinite(X_new.to_numpy(dtype=float)).all()


def test_persistence_baseline(df):
    X = FeatureBuilder().fit_transform(df)
    assert (PersistenceBaseline().predict(X) == df["DELAY_TIME"].to_numpy()).all()


def test_two_stage_fits_and_predicts(df):
    X = FeatureBuilder().fit_transform(df)
    model = TwoStageXGB(clf_params={"n_estimators": 10}, reg_params={"n_estimators": 20}, cv=2).fit(
        X, df["NEXT_DELAY"]
    )
    pred = model.predict(X)
    assert pred.shape == (len(df),)
    assert "PRED_DELAY_CLASS" in model.feature_names_
    # should beat predicting the mean on training data
    assert regression_metrics(df["NEXT_DELAY"], pred)["r2"] > 0.5


def test_metrics_perfect_prediction():
    m = regression_metrics([1, 2, 3], [1, 2, 3])
    assert m["mae"] == 0 and m["r2"] == 1 and m["within_5_min_pct"] == 100


def test_cli_end_to_end(tmp_path):
    from train_delay import cli

    data = tmp_path / "d.csv"
    cli.main(["generate-data", "--out", str(data), "--rows", "300"])
    model = tmp_path / "m.joblib"
    cli.main(
        ["train", "--data", str(data), "--out-dir", str(tmp_path / "r"), "--model", str(model)]
    )
    assert (tmp_path / "r" / "metrics.json").exists()
    assert (tmp_path / "r" / "figures" / "feature_importance.png").exists()
    out = tmp_path / "p.csv"
    cli.main(["predict", "--model", str(model), "--data", str(data), "--out", str(out)])
    assert "PREDICTED_NEXT_DELAY" in pd.read_csv(out).columns

"""Models: baselines, flat regressors and the two-stage XGBoost model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold

from train_delay.features import delay_class

SEED = 42


class PersistenceBaseline(BaseEstimator, RegressorMixin):
    """Predict that the next delay equals the current delay (DELAY_TIME)."""

    def fit(self, X: pd.DataFrame, y=None) -> PersistenceBaseline:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["DELAY_TIME"].to_numpy(dtype=float)


class TwoStageXGB(BaseEstimator, RegressorMixin):
    """Two-level model used in the internship report.

    Stage 1 is an XGBoost classifier that predicts the 5-minute delay class of
    NEXT_DELAY. Its predicted class is added as an extra feature
    (``PRED_DELAY_CLASS``) for the stage-2 XGBoost regressor, which predicts
    the delay in minutes.

    For the training rows the stage-1 class comes from ``cv`` out-of-fold
    predictions, so the regressor never sees a class the classifier produced on
    rows it was fitted on. At prediction time the classifier fitted on all
    training rows is used.
    """

    def __init__(self, clf_params: dict | None = None, reg_params: dict | None = None, cv: int = 3):
        self.clf_params = clf_params
        self.reg_params = reg_params
        self.cv = cv

    def _clf(self) -> xgb.XGBClassifier:
        params = {
            "n_estimators": 100,
            "max_depth": 5,
            "learning_rate": 0.1,
            "random_state": SEED,
            "device": "cpu",
        }
        params.update(self.clf_params or {})
        return xgb.XGBClassifier(**params)

    def _reg(self) -> xgb.XGBRegressor:
        params = {
            "n_estimators": 300,
            "max_depth": 7,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "random_state": SEED,
            "device": "cpu",
        }
        params.update(self.reg_params or {})
        return xgb.XGBRegressor(**params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> TwoStageXGB:
        classes = delay_class(y)
        # XGBoost needs labels 0..k-1, so remap if some classes never occur.
        self.classes_, remapped = np.unique(classes, return_inverse=True)
        oof = self._out_of_fold_classes(X, remapped)
        self.classifier_ = self._clf().fit(X, remapped)
        self.regressor_ = self._reg().fit(self._stack(X, self.classes_[oof]), y)
        self.feature_names_ = list(self._stack(X.iloc[:1], [0]).columns)
        return self

    def _out_of_fold_classes(self, X: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
        """Out-of-fold class predictions (as indices into ``classes_``).

        A fold's training part may be missing a rare class, so each fold's
        classifier gets its own 0..k-1 labels, mapped back afterwards.
        """
        oof = np.zeros(len(labels), dtype=int)
        for fit_idx, hold_idx in KFold(self.cv, shuffle=True, random_state=SEED).split(X):
            present, local = np.unique(labels[fit_idx], return_inverse=True)
            clf = self._clf().fit(X.iloc[fit_idx], local)
            oof[hold_idx] = present[clf.predict(X.iloc[hold_idx])]
        return oof

    def predict_class(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.classifier_.predict(X)]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.regressor_.predict(self._stack(X, self.predict_class(X)))

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.regressor_.feature_importances_

    @staticmethod
    def _stack(X: pd.DataFrame, predicted_class) -> pd.DataFrame:
        out = X.copy()
        out["PRED_DELAY_CLASS"] = np.asarray(predicted_class)
        return out


def build_models(n_jobs: int = 2) -> dict[str, BaseEstimator]:
    """The models compared in ``train``; the last one is the final model."""
    return {
        "persistence (NEXT_DELAY = DELAY_TIME)": PersistenceBaseline(),
        "random forest": RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=n_jobs),
        "gradient boosting": GradientBoostingRegressor(n_estimators=100, random_state=SEED),
        "xgboost (single stage)": xgb.XGBRegressor(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            random_state=SEED,
            n_jobs=n_jobs,
            device="cpu",
        ),
        "xgboost (two stage)": TwoStageXGB(
            clf_params={"n_jobs": n_jobs}, reg_params={"n_jobs": n_jobs}
        ),
    }


FINAL_MODEL = "xgboost (two stage)"

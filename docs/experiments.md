# Earlier experiments

The project started as a handful of standalone scripts (`main.py` to
`main8.py`, plus a few `predict*.py` files) that each read `data.csv`, did a
random 80/20 split and printed MAE / RMSE / R2. The clean package in `src/`
keeps the final approach; this is what the earlier steps tried, roughly in
order.

| step | what it did |
|---|---|
| `main` | Random forest (100 trees) on all columns with a standard scaler. Its feature ranking put `DELAY_TIME` far ahead of everything else (about 0.75 of the importance). |
| `main2` | Plain XGBoost regressor, one-hot encoding the categorical columns. |
| `main3` | XGBoost in a scaler / `SelectFromModel` / regressor pipeline, grid search over depth and learning rate, scored on MAE. |
| `main4` | XGBoost tuned with Hyperopt (TPE, 20 evaluations). |
| `main5` | LightGBM tuned with a grid search. |
| `main6` | A hand-written stacking ensemble: two XGBoost base models with out-of-fold predictions, an XGBoost meta model. |
| `main7` | Two-level LightGBM (the first model's predictions fed to a second). |
| `main8` | Added engineered features (delay rate, speed proxy, weekend flag, delay category), random-forest feature selection, then compared random forest, gradient boosting and XGBoost and ran a randomised search on the best. |
| `predict`, `predict_updated`, `predict_scaler` | Load a saved model, rebuild the same columns for a separate test file, write predictions, and report MAE, RMSE, R2 and the share of predictions within 5 to 30 minutes. |

The internship report describes the final model as a two-level XGBoost: a
classifier predicts the delay in 5-minute classes, and its output is a feature
for an XGBoost regressor. The script for that exact version is not among the
surviving scripts, so `src/train_delay/models.py` re-implements it from the report.
Two differences worth knowing:

- The stage-1 class fed to the regressor during training comes from
  out-of-fold predictions, so the regressor does not see classifier output on
  rows the classifier was fitted on.
- Hyperparameters are fixed values chosen in the same ranges the report lists,
  not the exact values the randomised search found, which I no longer have.

Some ideas from the report and early scripts were dropped: an
`EXPECTED_ARRIVAL_TIME` feature that needed an hour-of-day column, and
section-by-weekday interaction features. Neither column is in the CSV
schema kept here.

# Train Delay Predict

Predict how late a train will be at the next point on its route, given how late
it is now, which section it is in, what kind of train it is, and when it is
running.

This was my machine learning project during an internship at the Centre for
Railway Information Systems (CRIS), New Delhi, in May to July 2024. The data
came from CRIS and is **not included here**. The repository has the code, the
column schema, a small synthetic sample so everything runs, and the aggregate
results I measured on the real data.

## The problem

Indian Railways publishes estimated arrival times that passengers and
controllers act on. A delay that is 5 minutes at one station can be 40 at the
next, and the ETA shown is only useful if it follows that. If you can predict
the delay at the next station from what is known when the train enters a
section, you can show better ETAs and see which sections and times of day
repeatedly lose time.

Each row of the data is one train entering one section (the stretch between two
stations). The input is the delay it has now plus section, train type, calendar
and distance information. The target, `NEXT_DELAY`, is its delay at the next
point, in minutes (negative means early). This is a regression problem.

## Approach

1. **Data and validation** (`data.py`): check columns and types, flag
   out-of-range values, treat missing and infinite values as missing.
2. **Features** (`features.py`): median imputation, label encoding for
   `SECTION`, one-hot for `TRAIN_TYPE`, and four derived features:
   `DELAY_RATE` (delay per km), `SPEED` (a rough distance-over-allowance proxy),
   `IS_WEEKEND`, and `DELAY_SEVERITY` (current delay bucketed at 5, 15 and 30
   minutes). Train number, train-run id and serial number are identifiers and
   are left out. Everything is fitted on the training split only.
3. **Two-stage XGBoost** (`models.py`): an XGBoost classifier first predicts
   the delay in 5-minute classes (13 classes, 0 to 12). That predicted class
   becomes an extra feature for an XGBoost regressor that predicts the minutes.
   Training rows get out-of-fold classes so the regressor never sees classifier
   output on rows the classifier was fitted on.
4. **Comparison** (`train.py`): the same 80/20 random split (seed 42) scores a
   persistence baseline (`NEXT_DELAY = DELAY_TIME`), random forest, gradient
   boosting, single-stage XGBoost and the two-stage model.

The path to this version is in [docs/experiments.md](docs/experiments.md).

## Results on the real CRIS data

These numbers come from running this code on the real data (about 77,000
rows, 61,552 train / 15,389 test). **The data is not in the repository and the
synthetic sample will not reproduce these numbers.** Metrics are in minutes.

| model | MAE | RMSE | R2 | within 5 min | within 10 min | within 30 min |
|---|---|---|---|---|---|---|
| persistence (`NEXT_DELAY = DELAY_TIME`) | 16.11 | 50.92 | 0.266 | 41.0% | 59.5% | 88.0% |
| random forest | 12.78 | 23.41 | 0.845 | 41.9% | 63.4% | 89.8% |
| gradient boosting | 12.70 | 22.99 | 0.850 | 39.4% | 63.0% | 90.2% |
| xgboost (single stage) | 11.73 | 21.49 | 0.869 | 41.7% | 66.0% | 91.5% |
| xgboost (two stage) | 11.73 | 21.50 | 0.869 | 41.7% | 66.0% | 91.6% |

Full output is in [reports/metrics.json](reports/metrics.json).

For reference, the internship report gave MAE 11.97, RMSE 22.71 and R2 0.85 on
its test set for the two-stage model, with 42% of predictions within 5 minutes
and 91% within 30. That was a slightly different feature set and
hyperparameters, so the two sets of numbers are close but not identical.

![Residuals and cumulative absolute error](reports/figures/error_distribution.png)
![Top features](reports/figures/feature_importance.png)

Honest reading of these results:

- The two-stage model is no better than a single XGBoost regressor here: the
  MAE is the same to two decimals. The gain over random forest and gradient
  boosting comes from XGBoost, not from the extra stage. The two-stage design
  stays because it is what the project built, but I would not claim it helps.
- The headline R2 is flattered by the heavy right tail of delays: a few very
  late trains dominate the variance, and the worst misses are large (RMSE is
  about twice the MAE).
- Persistence is a strong baseline for small delays. About 41% of its
  predictions are already within 5 minutes, and the models only improve that
  slightly. Most of the gain is on big delays.
- The feature importance is dominated by `PRED_DELAY_CLASS`, `DELAY_TIME` and
  `DELAY_SEVERITY`, which all come from the current delay. Importance of the
  stage-1 class is partly credit for information already in the other
  features.
- The split is random. Rows from the same train run, section or day can land
  on both sides, so these scores are probably optimistic for forecasting
  genuinely new days. A split by date would be the right next check. The data
  covers roughly April to June 2022 only, so seasonal effects are not
  captured.
- There is no weather, track-occupancy or timetable data, which the papers
  cited in the internship report treat as important.

## Run it on the synthetic sample

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python -m train_delay generate-data          # writes data/sample_synthetic.csv
python -m train_delay train                  # compares models, writes reports/ and models/
python -m train_delay predict --data data/sample_synthetic.csv --out predictions.csv
python -m train_delay evaluate --data data/sample_synthetic.csv
python -m train_delay validate data/sample_synthetic.csv
```

`train` on the sample takes a few seconds and overwrites `reports/` with
numbers from synthetic data, so point it elsewhere to keep the committed
results:

```bash
python -m train_delay train --out-dir /tmp/synthetic_reports --model /tmp/model.joblib
```

To use your own data, make a CSV with the columns in
[data/schema.md](data/schema.md) and pass it with `--data`. Tests and linting:

```bash
pytest
ruff check .
```

The synthetic sample is made up: random section codes, train numbers and ids,
and a simple rule for the next delay. It exists to exercise the code, not to
say anything about trains. `python -m train_delay train` on it will show a
different ranking of models than the real data does.

## Project structure

```
src/train_delay/
  data.py        schema constants, validation, loading
  features.py    FeatureBuilder (imputation, encoding, derived features), delay classes
  models.py      persistence baseline, two-stage XGBoost, model list
  train.py       split, fit, compare, write metrics and plots
  evaluate.py    MAE / RMSE / R2 / within-N-minutes
  plots.py       feature importance and error distribution (aggregate only)
  predict.py     save / load model, predict a CSV
  synthetic.py   synthetic data generator
  cli.py         command line entry point
data/
  schema.md              column descriptions
  sample_synthetic.csv   600 synthetic rows
reports/                 metrics and plots from the real data (aggregates only)
tests/                   unit and end-to-end tests
docs/experiments.md      earlier scripts and what changed
```

## Notes

Built during the Machine Learning internship at CRIS (May to July 2024) as part
of the BITS Pilani Practice School programme. The dataset belongs to CRIS and is
not shared: no real rows, train ids or models trained on it are published here.
Only aggregate metrics and plots are. The hyperparameters in this repository
are fixed values in the ranges the original randomised search used, not the
values it found.

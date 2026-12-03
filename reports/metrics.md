| model | MAE | RMSE | R2 | within 5 min | within 10 min | within 30 min |
|---|---|---|---|---|---|---|
| persistence (NEXT_DELAY = DELAY_TIME) | 16.11 | 50.92 | 0.266 | 41.0% | 59.5% | 88.0% |
| random forest | 12.78 | 23.41 | 0.845 | 41.9% | 63.4% | 89.8% |
| gradient boosting | 12.70 | 22.99 | 0.850 | 39.4% | 63.0% | 90.2% |
| xgboost (single stage) | 11.73 | 21.49 | 0.869 | 41.7% | 66.0% | 91.5% |
| xgboost (two stage) | 11.73 | 21.50 | 0.869 | 41.7% | 66.0% | 91.6% |

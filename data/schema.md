# Data schema

The real dataset (about 77,000 rows for training, about 33,000 for a separate
test file) is a table of train running records from the Centre for Railway
Information Systems (CRIS). It is **not included** in this repository.
`sample_synthetic.csv` has the same columns but made-up values; it is produced
by `python -m train_delay generate-data` and is only there so the code runs.

One row is one train run entering one section (the stretch between two
stations), with the delay it had at that point. The target is the delay it
had at the next point. The meanings below are my understanding from the
internship report and the code, not an official CRIS data dictionary.

| column | type | meaning | used as model input |
|---|---|---|---|
| `TRAIN_NUMBER` | int | public train number | no (identifier) |
| `ID_TRAIN_DEF` | int | internal id of the train run | no (identifier) |
| `TRAIN_TYPE` | str | train category code, e.g. `SUF` superfast, `RAJ` Rajdhani, `MEX` mail/express | yes, one-hot |
| `SERIAL_NUMBER` | int | position of the section in the train's journey | no (identifier-like) |
| `SECTION` | str | `FROM-TO` station codes of the section | yes, label-encoded |
| `CURRENT_DISTANCE` | float, km | distance covered before entering this section | yes |
| `MONTH` | int 1-12 | month of the run | yes |
| `WEEKDAY` | int 1-7 | 1 = Monday ... 7 = Sunday | yes |
| `DELAY_TIME` | int, min | delay when entering the section (negative = early) | yes |
| `ALWNC` | float, min | allowance: delay the schedule allows to absorb in this section | yes |
| `DISTANCE` | float, km | length of the section | yes |
| `NEXT_DELAY` | int, min | **target**: the delay at the next point (negative = early) | no (target) |

The original report also lists `TRAIN_SUB_TYPE`, `TRAIN_START_DATE`,
`DIVISION_CODE`, `STATION_CODE`, `NEXT_STATION` and `NEXT_DISTANCE`. They were
in the raw extract but not in the CSVs the final scripts use (start date was
replaced by month and weekday; `DISTANCE = NEXT_DISTANCE - CURRENT_DISTANCE`).

## Derived features

Built in `src/train_delay/features.py`:

| feature | definition |
|---|---|
| `DELAY_RATE` | `DELAY_TIME / DISTANCE` |
| `SPEED` | `DISTANCE / ALWNC` (a rough proxy, not a real speed) |
| `IS_WEEKEND` | `WEEKDAY` is 6 or 7 |
| `DELAY_SEVERITY` | `DELAY_TIME` bucketed at 5, 15 and 30 minutes (0-3) |
| `PRED_DELAY_CLASS` | stage-1 classifier output, the 5-minute class of `NEXT_DELAY` (0-12) |

## Validation

`train_delay.data.validate` checks that all columns exist, the numeric ones are
numeric, and warns about values outside sensible ranges (month 1-12, weekday
1-7, distances 0-5000 km), missing values and infinities. Missing and infinite
numeric values are imputed with the training median.

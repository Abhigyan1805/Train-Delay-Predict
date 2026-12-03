"""Generate a small SYNTHETIC dataset with the same columns as the real one.

Nothing here comes from the CRIS data. Values are drawn from simple made-up
distributions with plausible ranges, and the section codes, train numbers and
IDs are random. The point is to let the pipeline run end to end; models trained
on this will not reproduce the results measured on the real data.
"""

from __future__ import annotations

import string
from pathlib import Path

import numpy as np
import pandas as pd

from train_delay.data import ALL_COLUMNS

TRAIN_TYPES = ["MEX", "SUF", "RAJ", "PAS", "SHT", "GR"]


def generate(n_rows: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    letters = np.array(list(string.ascii_uppercase))

    def code() -> str:
        return "".join(rng.choice(letters, size=rng.integers(2, 5)))

    sections = [f"{code()}-{code()}" for _ in range(25)]
    # Pretend each fake section has a fixed length.
    section_length = {s: round(float(rng.uniform(15, 250)), 2) for s in sections}

    section = rng.choice(sections, size=n_rows)
    distance = np.array([section_length[s] for s in section])
    current_distance = np.round(rng.uniform(0, 1500, n_rows), 2)

    # Delay entering the section: mostly small, with a heavy right tail.
    delay_time = np.round(rng.gamma(1.2, 9, n_rows) - 8).astype(int)
    heavy = rng.random(n_rows) < 0.03
    delay_time[heavy] += rng.integers(60, 250, heavy.sum())

    # Allowed running-time slack for the section, in minutes.
    allowance = np.round(distance / rng.uniform(25, 60, n_rows)).clip(0, 60)

    # Next delay: carries over most of the current delay, recovers a little on
    # long sections, plus noise. Made up, not fitted to any real data.
    next_delay = np.round(
        0.85 * delay_time - 0.02 * distance * (delay_time > 0) + rng.normal(0, 8, n_rows)
    ).astype(int)

    df = pd.DataFrame(
        {
            "TRAIN_NUMBER": rng.integers(10000, 20000, n_rows),
            "ID_TRAIN_DEF": rng.integers(900000, 999999, n_rows),
            "TRAIN_TYPE": rng.choice(
                TRAIN_TYPES, size=n_rows, p=[0.35, 0.2, 0.05, 0.25, 0.05, 0.1]
            ),
            "SERIAL_NUMBER": rng.integers(1, 200, n_rows),
            "SECTION": section,
            "CURRENT_DISTANCE": current_distance,
            "MONTH": rng.choice([4, 5, 6], size=n_rows),
            "WEEKDAY": rng.integers(1, 8, n_rows),
            "DELAY_TIME": delay_time,
            "ALWNC": allowance,
            "DISTANCE": distance,
            "NEXT_DELAY": next_delay,
        }
    )
    return df[ALL_COLUMNS]


def write(path: str | Path, n_rows: int = 600, seed: int = 0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate(n_rows, seed).to_csv(path, index=False)
    return path

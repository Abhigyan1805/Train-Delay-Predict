"""Regression metrics and summaries."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TOLERANCES = (5, 10, 15, 20, 30)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE, R2 and the share of predictions within +/- N minutes."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_true - y_pred)
    metrics = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }
    for tol in TOLERANCES:
        metrics[f"within_{tol}_min_pct"] = float((abs_err <= tol).mean() * 100)
    return metrics


def format_table(results: dict[str, dict[str, float]]) -> str:
    """Markdown table of metrics, one row per model."""
    header = "| model | MAE | RMSE | R2 | within 5 min | within 10 min | within 30 min |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    for name, m in results.items():
        lines.append(
            f"| {name} | {m['mae']:.2f} | {m['rmse']:.2f} | {m['r2']:.3f} | "
            f"{m['within_5_min_pct']:.1f}% | {m['within_10_min_pct']:.1f}% | "
            f"{m['within_30_min_pct']:.1f}% |"
        )
    return "\n".join(lines)

"""Aggregate plots. Nothing here draws individual records."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE = "#2a6f97"
GREY = "#6c757d"


def feature_importance(names, values, path: Path, top: int = 15) -> None:
    order = np.argsort(values)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([names[i] for i in order], np.asarray(values)[order], color=BLUE)
    ax.set_xlabel("XGBoost importance (gain share)")
    ax.set_title("Stage-2 regressor: top features")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def error_distribution(y_true, y_pred, path: Path, clip: float = 100) -> None:
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(np.clip(err, -clip, clip), bins=80, color=BLUE)
    axes[0].axvline(0, color=GREY, lw=1)
    axes[0].set_xlabel(f"prediction - actual (minutes, clipped to +/-{clip:g})")
    axes[0].set_ylabel("rows")
    axes[0].set_title("Residual distribution")

    abs_err = np.sort(np.abs(err))
    share = np.arange(1, len(abs_err) + 1) / len(abs_err) * 100
    axes[1].plot(abs_err, share, color=BLUE)
    axes[1].set_xlim(0, 60)
    axes[1].set_xlabel("absolute error (minutes)")
    axes[1].set_ylabel("% of predictions within")
    axes[1].set_title("Cumulative absolute error")
    axes[1].grid(alpha=0.3)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

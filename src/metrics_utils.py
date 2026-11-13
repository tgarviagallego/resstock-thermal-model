"""Evaluation metrics shared by the XGBoost and neural network scripts.

The task is a regression (k1, k2, k3 are continuous), so the metrics are the
regression ones: R2, MAE, RMSE, median absolute error and the Spearman
correlation (does the model rank the buildings correctly?).
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)


def target_metrics(y_true, y_pred):
    """Regression metrics of one target.

    Args:
        y_true: 1-D array with the real values (original units).
        y_pred: 1-D array with the predictions (original units).

    Returns:
        Dict with r2, mae, rmse, median_ae and spearman.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
    }


def format_metrics(m):
    """One-line summary of the metrics of target_metrics, for printing."""
    return (f"R2 = {m['r2']:.4f} | MAE = {m['mae']:.3e} | RMSE = {m['rmse']:.3e} | "
            f"Spearman = {m['spearman']:.3f}")

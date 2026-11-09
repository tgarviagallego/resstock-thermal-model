"""Evaluation metrics shared by the XGBoost and neural network scripts.

The task is a regression (k1, k2, k3 are continuous), so the main metrics are
the regression ones (R2, MAE, RMSE, ...). Classification metrics such as
accuracy or F1 are not defined for continuous values, so they are computed on
a discretized version of the target: each value is assigned to a quantile bin
(quartiles by default) whose edges come from the training set, and the bin of
the prediction is compared with the bin of the real value. They answer "does
the model place the building in the right range of k?".
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)

N_BINS = 4  # quartiles


def make_bin_edges(y_train, n_bins=N_BINS):
    """Quantile edges that split the training values of a target into n_bins bins.

    Args:
        y_train: 1-D array with the training values of one target.
        n_bins: Number of bins (4 = quartiles).

    Returns:
        Array with the n_bins - 1 interior edges.
    """
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    return np.quantile(np.asarray(y_train), quantiles)


def target_metrics(y_true, y_pred, edges):
    """Regression and binned-classification metrics of one target.

    Args:
        y_true: 1-D array with the real values (original units).
        y_pred: 1-D array with the predictions (original units).
        edges: Bin edges from make_bin_edges (computed on the training set).

    Returns:
        Dict with:
            r2, mae, rmse, median_ae, spearman: regression metrics.
            accuracy, balanced_accuracy: fraction of buildings placed in the
                right bin (balanced = mean recall per bin).
            accuracy_within_1: fraction placed in the right bin or a
                neighbouring one (the bins are ordered).
            precision_macro, recall_macro, f1_macro: averaged over the bins
                with the same weight for every bin.
            f1_weighted: F1 averaged weighting each bin by its size.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    true_bin = np.digitize(y_true, edges)
    pred_bin = np.digitize(y_pred, edges)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "accuracy": float(accuracy_score(true_bin, pred_bin)),
        "balanced_accuracy": float(balanced_accuracy_score(true_bin, pred_bin)),
        "accuracy_within_1": float(np.mean(np.abs(true_bin - pred_bin) <= 1)),
        "precision_macro": float(precision_score(true_bin, pred_bin, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(true_bin, pred_bin, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(true_bin, pred_bin, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(true_bin, pred_bin, average="weighted", zero_division=0)),
    }


def format_metrics(m):
    """One-line summary of the metrics of target_metrics, for printing."""
    return (f"R2 = {m['r2']:.4f} | MAE = {m['mae']:.3e} | RMSE = {m['rmse']:.3e} | "
            f"Spearman = {m['spearman']:.3f} | acc = {m['accuracy']:.3f} | "
            f"F1 = {m['f1_macro']:.3f}")

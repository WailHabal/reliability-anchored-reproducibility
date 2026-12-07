from __future__ import annotations

import numpy as np
from scipy import stats

def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_pred - y_true)))

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))

def pearson_r(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(stats.pearsonr(y_true, y_pred).statistic)

def calibration_slope_intercept(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2 or np.std(y_pred) == 0:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(y_pred, y_true, 1)
    return float(slope), float(intercept)

def prediction_spread(y_pred):
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "predicted_sd": float(np.std(y_pred, ddof=1)) if len(y_pred) > 1 else 0.0,
        "predicted_min": float(np.min(y_pred)) if len(y_pred) else float("nan"),
        "predicted_max": float(np.max(y_pred)) if len(y_pred) else float("nan"),
    }

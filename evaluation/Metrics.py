"""Evaluation metrics for predicted temperature histories.

All inputs are arrays of shape (n_curves, n_time) in degrees C on the common tau grid.

* rmse      : root-mean-square error over the whole curve, averaged over curves [K]
* peak_mae  : mean |peak(pred) - peak(true)| [K]
* t85_mae   : mean |t8/5(pred) - t8/5(true)| [s], cooling time from 800 C to 500 C
* t53_mae   : same for 500 C -> 300 C (defined for cooler probes where t8/5 is not)

Cooling times are only defined when the curve actually reaches the upper
threshold and cools through the lower one inside the time window; the MAE is
computed over curves where BOTH true and predicted values are defined, and the
number of such curves is reported (*_n) together with the number of curves where
the truth is defined (*_n_true).
"""
import numpy as np

import config as cfg


def _first_crossing(after, t_after, level):
    idx = np.where(after <= level)[0]
    if len(idx) == 0:
        return np.nan
    j = idx[0]
    if j == 0:
        return t_after[0]
    frac = (after[j - 1] - level) / (after[j - 1] - after[j])
    return t_after[j - 1] + frac * (t_after[j] - t_after[j - 1])


def cooling_time(T, tau, hi, lo):
    """Time to cool from `hi` to `lo` after the peak; NaN where undefined."""
    out = np.full(len(T), np.nan)
    for i, curve in enumerate(T):
        ip = int(np.argmax(curve))
        if curve[ip] < hi:
            continue
        t_hi = _first_crossing(curve[ip:], tau[ip:], hi)
        t_lo = _first_crossing(curve[ip:], tau[ip:], lo)
        if not (np.isnan(t_hi) or np.isnan(t_lo)):
            out[i] = t_lo - t_hi
    return out


def _cooling_error(T_true, T_pred, tau, hi, lo):
    ct, cp = cooling_time(T_true, tau, hi, lo), cooling_time(T_pred, tau, hi, lo)
    both = ~np.isnan(ct) & ~np.isnan(cp)
    mae = float(np.mean(np.abs(cp[both] - ct[both]))) if both.any() else np.nan
    return mae, int(both.sum()), int((~np.isnan(ct)).sum())


def evaluate(T_true, T_pred, tau=cfg.TAU):
    rmse = np.sqrt(np.mean((T_true - T_pred) ** 2, axis=1))
    peak = np.abs(T_pred.max(axis=1) - T_true.max(axis=1))
    t85, t85_n, t85_nt = _cooling_error(T_true, T_pred, tau, cfg.T_HI, cfg.T_LO)
    t53, t53_n, t53_nt = _cooling_error(T_true, T_pred, tau, 500.0, 300.0)
    return {
        "rmse": float(rmse.mean()),
        "peak_mae": float(peak.mean()),
        "t85_mae": t85, "t85_n": t85_n, "t85_n_true": t85_nt,
        "t53_mae": t53, "t53_n": t53_n, "t53_n_true": t53_nt,
        "n_curves": int(len(T_true)),
    }


def per_curve_rmse(T_true, T_pred):
    return np.sqrt(np.mean((T_true - T_pred) ** 2, axis=1))
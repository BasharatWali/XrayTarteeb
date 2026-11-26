"""Numpy-only metrics, so calibration runs on a hospital server without sklearn."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(x))
    xs = x[sorter]
    obs = np.r_[True, xs[1:] != xs[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y, s = np.asarray(y).astype(bool), np.asarray(s, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _avg_ranks(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def sens_spec(y: np.ndarray, s: np.ndarray, thr: float) -> tuple[float, float]:
    y, pred = np.asarray(y).astype(bool), np.asarray(s) >= thr
    sens = pred[y].mean() if y.any() else float("nan")
    spec = (~pred[~y]).mean() if (~y).any() else float("nan")
    return float(sens), float(spec)


def threshold_for_sensitivity(y: np.ndarray, s: np.ndarray, target: float) -> float:
    """Highest threshold whose sensitivity is at least target."""
    pos = np.sort(np.asarray(s)[np.asarray(y).astype(bool)])
    if len(pos) == 0:
        raise ValueError("no positive cases")
    k = int(np.floor((1 - target) * len(pos) + 1e-9))
    return float(pos[min(k, len(pos) - 1)])


def threshold_for_specificity(y: np.ndarray, s: np.ndarray, target: float) -> float:
    """Lowest threshold whose specificity is at least target."""
    neg = np.sort(np.asarray(s)[~np.asarray(y).astype(bool)])
    if len(neg) == 0:
        raise ValueError("no negative cases")
    idx = max(int(np.ceil(target * len(neg) - 1e-9)) - 1, 0)
    return float(np.nextafter(neg[idx], np.inf))


def bootstrap_ci(
    fn: Callable[[np.ndarray, np.ndarray], float],
    y: np.ndarray,
    s: np.ndarray,
    n: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Stratified percentile bootstrap, 95% interval."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y).astype(bool), np.asarray(s, float)
    pos, neg = np.nonzero(y)[0], np.nonzero(~y)[0]
    vals = []
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(fn(y[idx], s[idx]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def operating_point(y: np.ndarray, s: np.ndarray, thr: float, n_boot: int = 1000) -> dict:
    sens, spec = sens_spec(y, s, thr)
    return {
        "threshold": round(thr, 4),
        "sensitivity": round(sens, 3),
        "sensitivity_ci95": [round(v, 3) for v in bootstrap_ci(lambda a, b: sens_spec(a, b, thr)[0], y, s, n_boot)],
        "specificity": round(spec, 3),
        "specificity_ci95": [round(v, 3) for v in bootstrap_ci(lambda a, b: sens_spec(a, b, thr)[1], y, s, n_boot)],
        "flag_rate": round(float((np.asarray(s) >= thr).mean()), 3),
    }


def summary(y: np.ndarray, s: np.ndarray, n_boot: int = 1000) -> dict:
    return {
        "n": int(len(y)),
        "n_positive": int(np.sum(y)),
        "auc": round(roc_auc(y, s), 4),
        "auc_ci95": [round(v, 4) for v in bootstrap_ci(roc_auc, y, s, n_boot)],
    }

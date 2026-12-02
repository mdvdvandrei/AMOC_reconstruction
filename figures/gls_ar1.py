"""Helpers for the GLS trend estimates in figures/trend_tables.py.

Trends are fitted on annual (or block) means with
    y_t = a + b t + sigma_t u_t,
where sigma_t is the predicted uncertainty of the reconstruction and u_t is an
AR(1) process with unit marginal variance and lag-1 autocorrelation rho. The
slope standard error follows from a Prais-Winsten transform of y_t / sigma_t.
"""
from __future__ import annotations

import numpy as np


def estimate_rho_yw(y: np.ndarray, sigma_t: np.ndarray | None = None) -> float:
    """Yule-Walker lag-1 autocorrelation, optionally of y / sigma_t."""
    r = np.asarray(y, float)
    if sigma_t is not None:
        s = np.asarray(sigma_t, float); s = np.where(s > 1e-12, s, 1.0)
        r = r / s
    r = r - r.mean(); T = len(r)
    if T < 3: return 0.0
    c0 = float(np.dot(r, r) / T)
    if c0 <= 0 or not np.isfinite(c0): return 0.0
    c1 = float(np.dot(r[1:], r[:-1]) / (T - 1))
    rho = c1 / c0
    return float(np.clip(rho, -0.98, 0.98))


def rho_hat(Y):
    """Lag-1 of the residuals after removing a straight line, rows of Y at once."""
    Y = np.atleast_2d(np.asarray(Y, float))
    n = Y.shape[1]
    t = np.arange(n, dtype=float)
    X = np.column_stack([np.ones(n), t])
    R = Y - (np.linalg.pinv(X) @ Y.T).T @ X.T
    return (R[:, 1:] * R[:, :-1]).sum(1) / (R ** 2).sum(1)


def block_mean(v, L):
    """Means over consecutive non-overlapping blocks of length L."""
    v = np.asarray(v, float)
    n = len(v) // L
    return v[: n * L].reshape(n, L).mean(axis=1)


def gls_ar1_wald(y, sigma, years_per_step, rho_fixed=None):
    """OLS slope with GLS-AR(1) SE, heteroscedastic sigma. Sv/century.

    Returns the slope, its 2-sigma half-width and the rho used.
    rho_fixed: use this lag-1 autocorrelation instead of the Yule-Walker
    estimate of the series itself (a single short record gives a noisy rho;
    the CMIP ensemble gives a much better constrained one).
    """
    y = np.asarray(y, float)
    s = np.maximum(np.asarray(sigma, float), 1e-6)
    T = len(y)
    t = np.arange(T, dtype=float)

    X = np.c_[np.ones(T), t]
    beta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta_ols
    rho = (float(np.clip(estimate_rho_yw(resid / s), -0.99, 0.99))
           if rho_fixed is None else float(np.clip(rho_fixed, -0.99, 0.99)))

    # standardise, then Prais-Winsten
    z = y / s
    Z = X / s[:, None]
    c = np.sqrt(max(1.0 - rho ** 2, 1e-12))
    zt = np.empty(T)
    Zt = np.empty_like(Z)
    zt[0], Zt[0] = c * z[0], c * Z[0]
    zt[1:] = z[1:] - rho * z[:-1]
    Zt[1:] = Z[1:] - rho * Z[:-1]

    ZtZ_inv = np.linalg.pinv(Zt.T @ Zt)
    se = float(np.sqrt(max((1.0 - rho ** 2) * ZtZ_inv[1, 1], 0.0)))

    fac = 100.0 / years_per_step
    return float(beta_ols[1]) * fac, 2.0 * se * fac, rho

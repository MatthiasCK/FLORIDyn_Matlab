"""Utility functions shared across the EnKF module.

MATLAB originals: angSOWFA2world.m, readCovMatrix.m, GaspariAndCohn1999.m
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky


def ang_sowfa2world(deg_sowfa: np.ndarray) -> np.ndarray:
    """Convert SOWFA wind direction (deg, clockwise from north) to world
    coordinates (rad, counter-clockwise), used in trigonometric expressions.

    MATLAB: angSOWFA2world.m
        deg_World = 270 - deg_SOWFA
        rad_World = deg2rad(deg_World)
    """
    deg_world = 270.0 - np.asarray(deg_sowfa, dtype=float)
    return np.deg2rad(deg_world)


def read_cov_matrix(
    cov_data, n_t: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build a covariance matrix and its upper-triangular Cholesky factor.

    MATLAB: readCovMatrix.m

    Parameters
    ----------
    cov_data : scalar | array-like of length n_t | (n_t, n_t) array-like
        Scalar     -> sigma^2 * I_{n_t}
        1-D (n_t,) -> diag(cov_data)
        2-D (n_t, n_t) -> used directly
    n_t : int
        Number of turbines (= expected matrix dimension).

    Returns
    -------
    cov_mat  : (n_t, n_t) ndarray
    chol_sig : (n_t, n_t) ndarray  upper-triangular Cholesky factor
                                   (consistent with MATLAB ``chol()``)
    """
    arr = np.asarray(cov_data, dtype=float)
    if arr.size == 1:
        cov_mat = np.eye(n_t) * float(arr)
    elif arr.ndim == 1 and arr.size == n_t:
        cov_mat = np.diag(arr)
    elif arr.size == n_t * n_t:
        cov_mat = arr.reshape(n_t, n_t)
    else:
        raise ValueError(
            f"cov_data has size {arr.shape}; expected scalar, "
            f"({n_t},), or ({n_t},{n_t})."
        )
    # scipy cholesky returns upper triangular by default (lower=False),
    # matching MATLAB's chol().
    chol_sig = cholesky(cov_mat, lower=False)
    return cov_mat, chol_sig


def gaspari_and_cohn_1999(l: float, d: np.ndarray) -> np.ndarray:
    """Gaspari-Cohn (1999) 5th-order piecewise rational localization function.

    MATLAB: GaspariAndCohn1999.m

    Provides compact-support covariance localization for the Kalman gain:
    values are 1 at d=0 and taper smoothly to 0 at d=2c (c = sqrt(10/3)*l).

    Reference: "Localization in the Ensemble Kalman Filter", R.E. Petrie, 2008

    Parameters
    ----------
    l : float
        Cut-off length.
    d : ndarray
        Distance(s) to the measurement location.

    Returns
    -------
    cov : ndarray, same shape as d, values in [0, 1].
    """
    d = np.asarray(d, dtype=float)
    c = np.sqrt(10.0 / 3.0) * l
    r = d / c  # normalized distance

    # Inner polynomial  (0 <= d < c)
    inner = (((-1.0 / 4.0 * r + 1.0 / 2.0) * r + 5.0 / 8.0) * r - 5.0 / 3.0) * r * r + 1.0

    # Outer polynomial  (c <= d < 2c)
    # Guard against d==0 in the 2/3*(c/d) term; handled by isnan mask below.
    with np.errstate(divide="ignore", invalid="ignore"):
        outer = (
            ((((1.0 / 12.0 * r - 0.5) * r + 5.0 / 8.0) * r + 5.0 / 3.0) * r - 5.0) * r
            + 4.0
            - 2.0 / 3.0 * (c / d)
        )

    cov = (
        0.5 * (np.sign(d) - np.sign(d - c))       * inner
        + 0.5 * (np.sign(d - c) - np.sign(d - 2 * c)) * outer
    )
    # d == 0 produces NaN from the c/d term; replace with 1 (perfect correlation).
    cov = np.where(np.isnan(cov), 1.0, cov)
    return cov

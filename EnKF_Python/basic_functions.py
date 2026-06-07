"""Core EnKF linear-algebra primitives.

MATLAB originals:
  EnKF_AssignEnStates.m
  EnKF_StoreEnStates.m
  EnKF_CalcStateCov.m
  EnKF_CalcKalmanGain.m
  EnKF_distOPs.m

Indexing convention
-------------------
All Python functions use 0-based indices.  Where the MATLAB code has
iE (1-based), the Python argument is also named iE but is 0-based.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# State assignment / storage
# ---------------------------------------------------------------------------

def assign_ensemble_states(enkf, T, iE: int):
    """Copy the iE-th ensemble's wind-field and OP states into T.

    Called before running the forward model for ensemble member iE.
    MATLAB: EnKF_AssignEnStates.m  (iE was 1-based there, here 0-based)

    Parameters
    ----------
    enkf : EnKFState  (see preprocessing.py for field descriptions)
    T    : TurbineState
    iE   : int  0-based ensemble index

    Returns
    -------
    T with updated states_wf, states_op, states_t.
    """
    if enkf.vel.correct:
        T.states_wf[:, 0] = enkf.states_vel[:, iE]
    if enkf.dir.correct:
        T.states_wf[:, 1] = enkf.states_dir[:, iE]
    if enkf.ti.correct:
        T.states_wf[:, 2] = enkf.states_ti[:, iE]

    n = enkf.n_states_op
    T.states_op = enkf.states_op[:, iE * n : (iE + 1) * n].copy()

    n = enkf.n_states_t
    T.states_t = enkf.states_t[:, iE * n : (iE + 1) * n].copy()
    return T


def store_ensemble_states(enkf, M: pd.DataFrame, T, iE: int):
    """Store updated states and measurements from the iE-th forward model run.

    MATLAB: EnKF_StoreEnStates.m

    Parameters
    ----------
    enkf : EnKFState
    M    : DataFrame  – measurement table returned by the forward model.
           Must have column 'Power generated [MW]'.
    T    : TurbineState  (after forward-model run)
    iE   : int  0-based ensemble index

    Returns
    -------
    enkf with updated states, measurements, and interaction tables.
    """
    # Wind-field states
    if enkf.vel.correct:
        enkf.states_vel[:, iE] = T.states_wf[:, 0]
    if enkf.dir.correct:
        enkf.states_dir[:, iE] = T.states_wf[:, 1]
    if enkf.ti.correct:
        enkf.states_ti[:, iE] = T.states_wf[:, 2]

    # OP states
    n = enkf.n_states_op
    enkf.states_op[:, iE * n : (iE + 1) * n] = T.states_op

    # Turbine states
    n = enkf.n_states_t
    enkf.states_t[:, iE * n : (iE + 1) * n] = T.states_t

    # Measurements (append new rows)
    if enkf.M[iE] is None:
        enkf.M[iE] = M
    else:
        enkf.M[iE] = pd.concat([enkf.M[iE], M], ignore_index=True)

    # Last n_t power readings per ensemble
    enkf.output_pow[:, iE] = (
        enkf.M[iE]["Power generated [MW]"].values[-T.n_t :]
    )

    # Turbine interaction tables
    # T.dep[iT]     : list of upstream turbine IDs that influence turbine iT
    # T.int_ops[iT] : (n_influencers, 2) – OP indices [iOP1, iOP2]
    # T.weight[iT]  : (n_influencers, 3) – weights  [wOP1, wOP2, w_combined]
    for iT in range(T.n_t):
        dep = np.asarray(T.dep[iT]).reshape(-1, 1)
        if dep.size > 0:
            enkf.interaction[iE][iT] = np.hstack(
                [dep, T.int_ops[iT], T.weight[iT]]
            )
        else:
            enkf.interaction[iE][iT] = np.empty((0, 6))

    if hasattr(T, "c_vel"):
        enkf.weighted_interaction_vel[iE] = T.c_vel
    if hasattr(T, "c_dir"):
        enkf.weighted_interaction_dir[iE] = T.c_dir

    return enkf


# ---------------------------------------------------------------------------
# State-error covariance
# ---------------------------------------------------------------------------

def calc_state_cov(en_states: np.ndarray, n_e: int, *args, **kwargs):
    """Calculate the ensemble state-error covariance matrix.

    MATLAB: EnKF_CalcStateCov.m

    Supported methods
    -----------------
    'StartI' (default)
        Classic EnKF Cxx using turbine-inlet OPs as measurement proxies.
        Extra kwarg: start_i (ndarray, 0-based, shape (n_t,))
        Returns: C_xx  (n_states, n_t)

    'AdaptiveC'
        Time-varying C matrix built from OP interaction tables.
        Extra kwargs: interaction (list of lists), iE (int, 0-based),
                      n_t (int), n_op (int), start_i (ndarray, 0-based)
        Returns: C_xx (n_states, n_t),  C (n_t, n_states)

    'AdaptiveWeightedC'
        Full C_xx * C^T using a precomputed C matrix.
        Extra kwarg: C  (n_t, n_states)
        Returns: C_xx  (n_states, n_t)

    'InputOutput'
        Cross- and auto-covariance between states and model output.
        Extra kwarg: output  (n_t, n_e)
        Returns: C_xy (n_states, n_t),  C_yy (n_t, n_t)

    Positional shorthand
    --------------------
    calc_state_cov(states, n_e, start_i)  -> 'StartI' method
    """
    # Positional call: calc_state_cov(states, n_e, start_i_array)
    if len(args) == 1 and "method" not in kwargs:
        kwargs["method"] = "StartI"
        kwargs["start_i"] = np.asarray(args[0])

    method = kwargs.get("method", "StartI")
    en_mean = en_states.mean(axis=1, keepdims=True)  # (n_states, 1)
    diff = en_mean - en_states                        # (n_states, n_e)

    if method.lower() == "starti":
        start_i = np.asarray(kwargs["start_i"])
        # C_xx = (x_mean - X) * (x_mean[start_i] - X[start_i])^T / (nE-1)
        return diff @ (en_mean[start_i, 0] - en_states[start_i, :]).T / (n_e - 1)

    elif method.lower() == "adaptivec":
        interaction = kwargs["interaction"]
        iE      = kwargs["iE"]
        n_t     = kwargs["n_t"]
        n_op    = kwargs["n_op"]
        start_i = np.asarray(kwargs["start_i"])

        C_xx = np.zeros((n_op * n_t, n_t))
        C    = np.zeros((n_t, n_op * n_t))

        for iT in range(n_t):
            inter = interaction[iE][iT]
            if inter.size == 0 or inter[:, -1].sum() == 0:
                # No upstream influence – fall back to StartI
                C[iT, start_i[iT]] = 1.0
                C_xx[:, iT] = (
                    diff
                    @ (en_mean[start_i[iT], 0] - en_states[start_i[iT], :]).T
                    / (n_e - 1)
                )
            else:
                for row in inter:
                    C[iT, int(row[1])] += row[2] * row[5]
                    C[iT, int(row[3])] += row[4] * row[5]
                nze = C[iT, :] != 0
                C_xx[:, iT] = (
                    diff
                    @ ((en_mean[nze, 0] - en_states[nze, :]).T @ C[iT, nze])
                    / (n_e - 1)
                )
        return C_xx, C

    elif method.lower() == "adaptiveweightedc":
        C = np.asarray(kwargs["C"])  # (n_t, n_states)
        full_cxx = diff @ diff.T / (n_e - 1)  # (n_states, n_states)
        return full_cxx @ C.T

    elif method.lower() == "inputoutput":
        out_states = np.asarray(kwargs["output"])  # (n_t, n_e)
        out_mean   = out_states.mean(axis=1, keepdims=True)
        out_diff   = out_mean - out_states          # (n_t, n_e)
        C_xy = diff     @ out_diff.T / (n_e - 1)   # (n_states, n_t)
        C_yy = out_diff @ out_diff.T / (n_e - 1)   # (n_t, n_t)
        return C_xy, C_yy

    else:
        raise ValueError(f"Unknown calc_state_cov method '{method}'")


# ---------------------------------------------------------------------------
# Kalman gain
# ---------------------------------------------------------------------------

def _rdivide(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Right-division  A / B  =  A @ inv(B).

    MATLAB: ``A / B``  solves  X B = A, i.e.  B^T X^T = A^T.
    """
    return np.linalg.solve(B.T, A.T).T


def calc_kalman_gain(method: str, **kwargs) -> np.ndarray:
    """Compute the Kalman gain matrix K.

    MATLAB: EnKF_CalcKalmanGain.m

    General formula (Evensen 2009, Eq. 4.37):
        K = C_f,xx M^T  (M C_f,xx M^T + C_ee)^{-1}
    In callers, C_xx already incorporates M^T (saves computation).

    Supported methods
    -----------------
    'StartI_Cxx_Cee'
        K = Cxx / (Cxx[StartI] + Cee)
        kwargs: Cxx (n_states, n_t), Cee (n_t, n_t), StartI (n_t,) 0-based

    'C_Cxx_Cee'
        K = Cxx / (C @ Cxx + Cee)
        kwargs: Cxx, Cee, C (n_t, n_states)

    'C_Cxx_Cee_Loc'
        Localized version of 'C_Cxx_Cee'.
        kwargs: Cxx, Cee, C, Loc (n_states, n_t)

    'StartI_Cxx_Cee_Loc'
        Localized version of 'StartI_Cxx_Cee'.
        kwargs: Cxx, Cee, StartI, Loc

    'Cxy_Cyy_Cee'
        K = Cxy / (Cyy + Cee)
        kwargs: Cxy (n_states, n_t), Cyy (n_t, n_t), Cee (n_t, n_t)

    'Cxy_Cyy_Cee_Loc'
        Localized version of 'Cxy_Cyy_Cee'.
        kwargs: Cxy, Cyy, Cee, Loc
        NOTE: Loc rows are sub-sampled at turbine-inlet OP indices to scale
        Cyy (Loc has shape (n_states, n_t); only every n_op-th row matters).
    """
    m = method.lower()

    if m == "starti_cxx_cee":
        Cxx = np.asarray(kwargs["Cxx"])
        Cee = np.asarray(kwargs["Cee"])
        si  = np.asarray(kwargs["StartI"])
        return _rdivide(Cxx, Cxx[si, :] + Cee)

    elif m == "c_cxx_cee":
        Cxx = np.asarray(kwargs["Cxx"])
        Cee = np.asarray(kwargs["Cee"])
        C   = np.asarray(kwargs["C"])
        return _rdivide(Cxx, C @ Cxx + Cee)

    elif m == "c_cxx_cee_loc":
        Cxx = np.asarray(kwargs["Cxx"])
        Cee = np.asarray(kwargs["Cee"])
        C   = np.asarray(kwargs["C"])
        loc = np.asarray(kwargs["Loc"])
        lCxx = loc * Cxx
        return _rdivide(lCxx, C @ lCxx + Cee)

    elif m == "starti_cxx_cee_loc":
        Cxx = np.asarray(kwargs["Cxx"])
        Cee = np.asarray(kwargs["Cee"])
        si  = np.asarray(kwargs["StartI"])
        loc = np.asarray(kwargs["Loc"])
        lCxx = loc * Cxx
        return _rdivide(lCxx, loc[si, :] * Cxx[si, :] + Cee)

    elif m == "cxy_cyy_cee":
        Cxy = np.asarray(kwargs["Cxy"])
        Cyy = np.asarray(kwargs["Cyy"])
        Cee = np.asarray(kwargs["Cee"])
        return _rdivide(Cxy, Cyy + Cee)

    elif m == "cxy_cyy_cee_loc":
        Cxy = np.asarray(kwargs["Cxy"])
        Cyy = np.asarray(kwargs["Cyy"])
        Cee = np.asarray(kwargs["Cee"])
        loc = np.asarray(kwargs["Loc"])
        # MATLAB: K = (loc.*Cxy) / (Cyy .* loc(1:200:end,:) + Cee)
        # loc(1:200:end,:) selects the turbine-inlet rows (one per turbine,
        # stepping by n_op).  Infer n_op from matrix shapes.
        n_op = Cxy.shape[0] // Cyy.shape[0]
        loc_start = loc[::n_op, :]      # (n_t, n_t)
        return _rdivide(loc * Cxy, Cyy * loc_start + Cee)

    else:
        raise ValueError(f"Unknown Kalman gain method '{method}'")


# ---------------------------------------------------------------------------
# OP distance
# ---------------------------------------------------------------------------

def dist_ops(ops_tmp: np.ndarray, start_i: np.ndarray) -> np.ndarray:
    """3-D Euclidean distance from every OP to each turbine reference OP.

    MATLAB: EnKF_distOPs.m
        distOPs = sqrt( (x - x[StartI]')^2 + (y - y[StartI]')^2
                        + (z - z[StartI]')^2 )

    Parameters
    ----------
    ops_tmp : (n_op*n_t, >=3)  OP positions [x, y, z, ...]
    start_i : (n_t,) int  0-based indices of turbine reference OPs

    Returns
    -------
    dist : (n_op*n_t, n_t)
    """
    start_i = np.asarray(start_i, dtype=int)
    ref = ops_tmp[start_i, :3]               # (n_t, 3)
    # Broadcasting: (n_op*n_t, 1) - (n_t,) = (n_op*n_t, n_t)
    d2 = (ops_tmp[:, 0:1] - ref[:, 0]) ** 2
    d2 += (ops_tmp[:, 1:2] - ref[:, 1]) ** 2
    d2 += (ops_tmp[:, 2:3] - ref[:, 2]) ** 2
    return np.sqrt(d2)

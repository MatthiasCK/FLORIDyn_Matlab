"""Projection between ensemble and 'true' (mean) OP coordinates.

MATLAB originals:
  EnKF_projectOntoTrueState.m
  EnKF_projectOntoEnsembleState.m
  EnKF_calcC_uC_phi.m
  getWeightsT.m  (FLORIDynCL/)
"""
from __future__ import annotations

import numpy as np

from .utils import ang_sowfa2world
from .basic_functions import assign_ensemble_states


# ---------------------------------------------------------------------------
# Weight matrix
# ---------------------------------------------------------------------------

def get_weights_t(
    X: np.ndarray,
    Y: np.ndarray,
    T,
    Dyn,
    time_step: float,
) -> np.ndarray:
    """Distance-and-age-weighted interpolation matrix from OP space to query points.

    MATLAB: getWeightsT.m  (FLORIDynCL/)

    The wind direction at each query point is estimated first (from nearby OPs),
    then distances are re-projected into down- and cross-wind components.

    Parameters
    ----------
    X, Y     : (n_query,) – query point coordinates.
    T        : TurbineState with states_op (n_op*n_t, >=2) and
               states_wf (n_op*n_t, 3) [col 1 = wind direction in SOWFA deg].
    Dyn      : object with IterSigma_DW, IterSigma_CW, IterSigma_time.
    time_step : float – simulation time step [s].

    Returns
    -------
    W : (n_query, n_op*n_t)  un-normalised weight matrix.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    op_x = T.states_op[:, 0]   # (n_op*n_t,)
    op_y = T.states_op[:, 1]   # (n_op*n_t,)

    # Cartesian distances from query points to every OP
    dist_x = X[:, None] - op_x[None, :]    # (n_query, n_op*n_t)
    dist_y = Y[:, None] - op_y[None, :]

    # Weighted mean wind direction at each query point
    w_phi = np.exp(-(dist_x ** 2 + dist_y ** 2) / (2 * Dyn.IterSigma_DW ** 2))
    phi   = (w_phi @ T.states_wf[:, 1]) / w_phi.sum(axis=1)   # (n_query,)

    phi_world = ang_sowfa2world(phi)   # (n_query,) in radians

    # Re-project onto down-/cross-wind axes
    c_phi = np.cos(phi_world)[:, None]
    s_phi = np.sin(phi_world)[:, None]

    dist_dw = c_phi * dist_x + s_phi * dist_y
    dist_cw = s_phi * dist_x - c_phi * dist_y

    # Spatial Gaussian weights
    W = np.exp(
        -dist_dw ** 2 / (2 * Dyn.IterSigma_DW ** 2)
        - dist_cw ** 2 / (2 * Dyn.IterSigma_CW ** 2)
    )

    # Temporal decay (OP age):  OP index 0 = newest, index n_op-1 = oldest
    age = np.arange(T.n_op, dtype=float) * time_step   # (n_op,)
    time_weight = np.exp(-(age ** 2) / (2 * Dyn.IterSigma_time ** 2))
    time_weight_tiled = np.tile(time_weight, T.n_t)     # (n_op*n_t,)

    W = W * time_weight_tiled
    return W


# ---------------------------------------------------------------------------
# Projection onto the common 'true' OP grid
# ---------------------------------------------------------------------------

def project_onto_true_state(
    enkf, Sim, T, state_index: int
) -> tuple[object, np.ndarray]:
    """Project per-ensemble wind-field states onto the mean OP positions.

    Before the Kalman update, all ensembles must be expressed at a common set
    of OP locations.  This function:
      1. Computes the mean OP positions across all ensembles (= "true" grid).
      2. For each ensemble, builds a spatial-temporal weight matrix W.
      3. Projects the ensemble state values onto the true grid.

    MATLAB: EnKF_projectOntoTrueState.m

    Parameters
    ----------
    enkf        : EnKFState
    Sim         : object with Dyn (sub-struct with Vel, Dir), TimeStep.
    T           : TurbineState
    state_index : int  1 → velocity, 2 → direction  (1-based, matching MATLAB)

    Returns
    -------
    enkf     : updated EnKFState (States.Vel or States.Dir replaced,
               weight matrices stored in enkf.vel.W or enkf.dir.W).
    true_pos : (n_op*n_t, 2)  mean OP positions used as the common grid.
    """
    if state_index == 1:
        Dyn = Sim.Dyn.Vel
        val = enkf.states_vel.copy()  # (n_op*n_t, n_e)
    elif state_index == 2:
        Dyn = Sim.Dyn.Dir
        val = enkf.states_dir.copy()
    else:
        raise ValueError("state_index must be 1 (velocity) or 2 (direction)")

    n_states_op = enkf.n_states_op

    # Step 1: Mean OP positions across all ensembles
    # states_op layout: (n_op*n_t, n_states_op * n_e)
    # x positions are column 0 of each block, y positions are column 1.
    x_all = enkf.states_op[:, 0::n_states_op]    # (n_op*n_t, n_e)
    y_all = enkf.states_op[:, 1::n_states_op]
    true_pos = np.column_stack([x_all.mean(axis=1), y_all.mean(axis=1)])
    # shape: (n_op*n_t, 2)

    val_true   = np.zeros_like(val)
    weight_mat = [None] * enkf.n_e

    # Step 2: For each ensemble, interpolate its states onto the true grid
    for iE in range(enkf.n_e):
        T = assign_ensemble_states(enkf, T, iE)

        W = get_weights_t(true_pos[:, 0], true_pos[:, 1], T, Dyn, Sim.TimeStep)
        W = W / W.sum(axis=1, keepdims=True)   # row-normalise
        weight_mat[iE] = W

        val_true[:, iE] = W @ val[:, iE]

    # Step 3: Store results
    if state_index == 1:
        enkf.vel.W      = weight_mat
        enkf.states_vel = val_true
    else:
        enkf.dir.W      = weight_mat
        enkf.states_dir = val_true

    return enkf, true_pos


# ---------------------------------------------------------------------------
# Back-projection onto the original ensemble grid
# ---------------------------------------------------------------------------

def project_onto_ensemble_state(enkf, state_index: int) -> object:
    """Invert the projection: map true-grid states back to per-ensemble OPs.

    MATLAB: EnKF_projectOntoEnsembleState.m
        val_ensemble = W \\ val_true   (least-squares)

    Parameters
    ----------
    enkf        : EnKFState  (must have vel.W / dir.W already set)
    state_index : int  1 = velocity, 2 = direction  (1-based)
    """
    if state_index == 1:
        W_list = enkf.vel.W
        val    = enkf.states_vel
    elif state_index == 2:
        W_list = enkf.dir.W
        val    = enkf.states_dir
    else:
        raise ValueError("state_index must be 1 or 2")

    for iE in range(enkf.n_e):
        # MATLAB: linsolve(W, val)  =  W \ val  (solve W @ x = val for x)
        val[:, iE] = np.linalg.solve(W_list[iE], val[:, iE])

    return enkf


# ---------------------------------------------------------------------------
# C_u and C_phi matrices (turbine-to-OP influence weights)
# ---------------------------------------------------------------------------

def calc_c_u_c_phi(
    true_pos: np.ndarray,
    true_wind_dir: np.ndarray,
    Dyn,
    T_pos: np.ndarray,
    T_nOP: int,
    time_step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute turbine-to-OP weight matrices C_u (velocity) and C_phi (direction).

    Used to evaluate the power at turbine locations from the distributed OP
    wind-field states after projection onto the true grid.

    MATLAB: EnKF_calcC_uC_phi.m

    Parameters
    ----------
    true_pos      : (n_op*n_t, 2)  mean OP positions.
    true_wind_dir : (n_op*n_t,)    mean wind direction [SOWFA deg].
    Dyn           : object with Vel.IterSigma_DW/CW/time, Dir.IterSigma_DW/CW/time.
    T_pos         : (n_t, 2)       turbine base positions.
    T_nOP         : int            number of OPs per turbine.
    time_step     : float          simulation time step [s].

    Returns
    -------
    C_u   : (n_t, n_op*n_t)  normalised velocity weights.
    C_phi : (n_t, n_op*n_t)  normalised direction weights.
    """
    n_t = T_pos.shape[0]

    # Distances from turbine positions to every OP
    # dist_x[iT, iOP] = T_pos[iT,0] - true_pos[iOP,0]
    dist_x = T_pos[:, 0:1] - true_pos[:, 0]   # (n_t, n_op*n_t)
    dist_y = T_pos[:, 1:2] - true_pos[:, 1]

    # Weighted mean wind direction at each turbine location
    w_phi = np.exp(
        -(dist_x ** 2 + dist_y ** 2) / (2 * Dyn.Dir.IterSigma_DW ** 2)
    )
    phi   = (w_phi @ true_wind_dir) / w_phi.sum(axis=1)  # (n_t,)
    phi_w = ang_sowfa2world(phi)                           # radians

    c_phi_arr = np.cos(phi_w)[:, None]
    s_phi_arr = np.sin(phi_w)[:, None]

    dist_dw = c_phi_arr * dist_x + s_phi_arr * dist_y
    dist_cw = s_phi_arr * dist_x - c_phi_arr * dist_y

    # Time decay
    age         = np.arange(T_nOP, dtype=float) * time_step
    time_weight = np.exp(-(age ** 2) / (2 * Dyn.Vel.IterSigma_time ** 2))
    time_tiled  = np.tile(time_weight, n_t)   # (n_op*n_t,)

    # C_u  (velocity weights)
    C_u = np.exp(
        -dist_dw ** 2 / (2 * Dyn.Vel.IterSigma_DW ** 2)
        - dist_cw ** 2 / (2 * Dyn.Vel.IterSigma_CW ** 2)
    )
    C_u = C_u * time_tiled
    C_u = C_u / C_u.sum(axis=1, keepdims=True)

    # C_phi  (direction weights, separate sigmas)
    time_phi   = np.exp(-(age ** 2) / (2 * Dyn.Dir.IterSigma_time ** 2))
    time_tiled_phi = np.tile(time_phi, n_t)

    C_phi = np.exp(
        -dist_dw ** 2 / (2 * Dyn.Dir.IterSigma_DW ** 2)
        - dist_cw ** 2 / (2 * Dyn.Dir.IterSigma_CW ** 2)
    )
    C_phi = C_phi * time_tiled_phi
    C_phi = C_phi / C_phi.sum(axis=1, keepdims=True)

    return C_u, C_phi

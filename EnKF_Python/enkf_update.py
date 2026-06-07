"""Main EnKF assimilation cycle.

Translates the update logic in:
  main_EnKF_base.m   – stand-alone EnKF loop
  CLC_EnKF.m         – per-step update inside the closed-loop controller

The two MATLAB scripts share an identical correction block; the difference
is only the outer loop.  Here both are provided as a single reusable function.

Usage (standalone EnKF)
-----------------------
    from EnKF_Python import enkf_preprocessing, enkf_update_step

    enkf, Wind = enkf_preprocessing(enkf, T, Wind, Sim)

    for iS in range(enkf.sim.sections):
        Sim.StartTime  = enkf.sim.start_time + iS * enkf.sim.sec_dur
        Sim.EndTime    = enkf.sim.start_time + (iS + 1) * enkf.sim.sec_dur
        Sim.n_sim_steps = enkf.n_s

        enkf = enkf_update_step(
            enkf, T, Wind, Sim, Con, Vis,
            param_floridyn, param_floris,
            pow_sowfa,          # (n_meas, 3) array: [turbine_id, time, power_MW]
            forward_model,      # callable: T, M = forward_model(T, Wind, Sim, ...)
        )

Usage (closed-loop, called each time.stepEnKF)
-----------------------------------------------
    Sim.StartTime   = time.current - time.step_enkf
    Sim.EndTime     = time.current
    Sim.n_sim_steps = enkf.n_s

    enkf = enkf_update_step(enkf, T, Wind, Sim, Con, Vis,
                             param_floridyn, param_floris,
                             pow_sowfa, forward_model,
                             current_time=time.current)
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .basic_functions import (
    assign_ensemble_states,
    store_ensemble_states,
    calc_state_cov,
    calc_kalman_gain,
    dist_ops,
)
from .projection import (
    project_onto_true_state,
    calc_c_u_c_phi,
)
from .measurements import (
    get_wf_inputs,
    calc_power,
    get_ave_foreign_reduction,
)
from .utils import gaspari_and_cohn_1999


def enkf_update_step(
    enkf,
    T,
    Wind,
    Sim,
    Con,
    Vis,
    param_floridyn,
    param_floris,
    pow_sowfa: np.ndarray,
    forward_model: Callable,
    *,
    project_onto_true: bool = True,
    current_time: float = None,
    rng: np.random.Generator = None,
) -> object:
    """Run one full EnKF assimilation step.

    MATLAB originals: CLC_EnKF.m + main_EnKF_base.m (correction block)

    The function:
      1. Runs the forward model for each ensemble member.
      2. Projects ensemble states onto the common 'true' OP grid.
      3. Computes state-error covariance matrices.
      4. Reads the measurement vector from the validation source.
      5. Computes the Kalman gain and applies the state correction.

    Parameters
    ----------
    enkf            : EnKFState  (from enkf_preprocessing)
    T               : TurbineState
    Wind            : wind-field object
    Sim             : simulation settings (StartTime, EndTime, TimeStep,
                      n_sim_steps, Dyn)
    Con             : controller settings (passed through to forward model)
    Vis             : visualisation settings (passed through)
    param_floridyn  : FLORIDyn parameters
    param_floris    : FLORIS parameters (air_den, eta, p_p)
    pow_sowfa       : (n_meas * n_t, 3) array [turbine_id, time, power_MW]
                      – measured power from SOWFA / LES used as the
                      observation vector d_P.
    forward_model   : callable
                      Signature: T, M = forward_model(T, Wind, Sim, Con,
                                                       Vis, param_floridyn,
                                                       param_floris)
                      M must be a DataFrame with column 'Power generated [MW]'.
    project_onto_true : bool, default True
                      Whether to project onto the common true OP grid
                      before the Kalman update (recommended).
    current_time    : float, optional
                      World time used to look up the power measurement in
                      pow_sowfa.  If None, Sim.EndTime is used.
    rng             : numpy Generator, optional
                      Random-number generator for reproducibility.

    Returns
    -------
    enkf : EnKFState with updated ensemble states.
    """
    if rng is None:
        rng = np.random.default_rng()

    obs_time = current_time if current_time is not None else Sim.EndTime

    # =========================================================================
    # 1.  Run the forward model for each ensemble member
    # =========================================================================
    for iE in range(enkf.n_e):
        T = assign_ensemble_states(enkf, T, iE)

        T, M = forward_model(T, Wind, Sim, Con, Vis, param_floridyn, param_floris)

        enkf = store_ensemble_states(enkf, M, T, iE)

    # =========================================================================
    # 2.  Project onto the common 'true' OP grid
    # =========================================================================
    if project_onto_true and enkf.vel.correct:
        enkf, _          = project_onto_true_state(enkf, Sim, T, 1)   # velocity
        enkf, true_pos   = project_onto_true_state(enkf, Sim, T, 2)   # direction

        # C matrices from turbine positions to projected OP states
        C_u, C_phi = calc_c_u_c_phi(
            true_pos,
            enkf.states_dir.mean(axis=1),
            Sim.Dyn,
            T.pos_base,
            T.n_op,
            Sim.TimeStep,
        )

    # =========================================================================
    # 3.  State-error covariance matrices
    # =========================================================================
    if enkf.vel.correct:
        # Power based on projected states
        P, enkf = calc_power(C_u, enkf, T.D, param_floris, T.start_i)

        # Input/output covariance: state vs. power
        C_xy_vel, C_yy_vel = calc_state_cov(
            enkf.states_vel, enkf.n_e,
            method="InputOutput", output=P,
        )

    if enkf.dir.correct:
        C_xx_dir = calc_state_cov(enkf.states_dir, enkf.n_e, T.start_i)

    if enkf.ti.correct:
        C_xx_ti = calc_state_cov(enkf.states_ti, enkf.n_e, T.start_i)

    # =========================================================================
    # 4.  Measurement vector from the validation source
    # =========================================================================
    # d[:,0] = wind speed, d[:,1] = wind direction, d[:,2] = TI  at each turbine
    d, enkf = get_wf_inputs(enkf, Sim, T, param_floris)

    # Measured power from SOWFA/LES at obs_time (n_t,)
    # pow_sowfa layout: every n_t rows share the same time step.
    n_t = T.n_t
    pow_times = pow_sowfa[::n_t, 1]              # unique time values
    pow_vals  = pow_sowfa[:, 2].reshape(-1, n_t)  # (n_times, n_t)
    d_P = np.interp(obs_time, pow_times, pow_vals.T).flatten()
    # d_P : (n_t,)

    # =========================================================================
    # 5.  Kalman correction for each ensemble member
    # =========================================================================
    # x_a,j = x_f,j + K * (d_j - M * x_f,j)      [Evensen 2009, Eq. 4.37]
    for iE in range(enkf.n_e):

        # --- Localization matrix (distance-based) ---
        need_loc = enkf.vel.loc or enkf.dir.loc or enkf.ti.loc
        if need_loc:
            n = enkf.n_states_op
            ops_tmp = enkf.states_op[:, iE * n : iE * n + 3]
            dist = dist_ops(ops_tmp, T.start_i)   # (n_op*n_t, n_t)

        # ---- Velocity correction (driven by power mismatch) -----------------
        if enkf.vel.correct:
            if enkf.vel.loc:
                loc_cov = gaspari_and_cohn_1999(enkf.vel.cut_off_length, dist)
            else:
                loc_cov = np.ones_like(C_xy_vel)

            K = calc_kalman_gain(
                "Cxy_Cyy_Cee_Loc",
                Cxy=C_xy_vel,
                Cyy=C_yy_vel,
                Cee=enkf.vel.c_ee,
                Loc=loc_cov,
            )

            # Perturb power measurement  d_P_j = d_P + noise
            d_P_j = d_P + rng.standard_normal(n_t) @ enkf.output.c_ee_pow_chol

            enkf.states_vel[:, iE] += K @ (d_P_j - enkf.output_pow[:, iE])

        # ---- Direction correction (driven by wind direction measurement) ----
        if enkf.dir.correct:
            if enkf.dir.loc:
                loc_cov = gaspari_and_cohn_1999(enkf.dir.cut_off_length, dist)
            else:
                loc_cov = np.ones((enkf.states_dir.shape[0], n_t))

            K = calc_kalman_gain(
                "C_Cxx_Cee_Loc",
                Cxx=C_xx_dir,
                Cee=enkf.dir.c_ee,
                C=C_phi,
                Loc=loc_cov,
            )

            # Perturb direction measurement
            d_dir_j = d[:, 1] + rng.standard_normal(n_t) @ enkf.dir.c_ee_chol

            enkf.states_dir[:, iE] += K @ (
                d_dir_j - enkf.states_dir[T.start_i, iE]
            )

        # ---- TI correction (driven by TI measurement) -----------------------
        if enkf.ti.correct:
            if enkf.ti.loc:
                loc_cov = gaspari_and_cohn_1999(enkf.ti.cut_off_length, dist)
                K = (loc_cov * C_xx_ti) / (
                    loc_cov[T.start_i, :] * C_xx_ti[T.start_i, :] + enkf.ti.c_ee
                )
            else:
                K = C_xx_ti / (C_xx_ti[T.start_i, :] + enkf.ti.c_ee)

            d_ti_j = d[:, 2] + rng.standard_normal(n_t) @ enkf.ti.c_ee_chol

            enkf.states_ti[:, iE] += K @ (
                d_ti_j - enkf.states_ti[T.start_i, iE]
            )

    return enkf

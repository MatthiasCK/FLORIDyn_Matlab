"""Measurement-related helpers: power calculation, wind-field inputs,
mean measurements across ensembles.

MATLAB originals:
  EnKF_calcPower.m
  EnKF_overwritePowerM.m
  EnKF_GetAveForeignReduction.m
  EnKF_getMeanMeasurements.m
  EnKF_getMeanState.m
  EnKF_GetWFInputs.m
  EnKF_InterpolateWFInputs.m
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Power calculation
# ---------------------------------------------------------------------------

def calc_power(
    C_u: np.ndarray,
    enkf,
    T_D: np.ndarray,
    param_floris,
    T_start_i: np.ndarray,
) -> tuple[np.ndarray, object]:
    """Estimate turbine power from the projected wind-field states.

    Called after projecting onto the common true OP grid.
    MATLAB: EnKF_calcPower.m

    Parameters
    ----------
    C_u         : (n_t, n_op*n_t)  normalised velocity weights.
    enkf        : EnKFState
    T_D         : (n_t,)  turbine diameters [m].
    param_floris : object  with .air_den (float) and .eta, .p_p (floats).
    T_start_i   : (n_t,) int  0-based turbine-inlet OP indices.

    Returns
    -------
    P    : (n_t, n_e)  estimated power per turbine per ensemble [MW].
    enkf : EnKFState with overwritten power measurements.
    """
    n_t = len(T_D)
    Vel = enkf.states_vel         # (n_op*n_t, n_e)

    # Yaw angles from turbine states (column 1 = yaw, 0-indexed)
    # states_t layout: (n_t, n_states_t * n_e); T_start_i selects inlet rows
    n_s = enkf.n_states_t
    yaw_rad = np.deg2rad(
        enkf.states_t[T_start_i, 1::n_s]    # (n_t, n_e)
    )

    # Average foreign wake-speed reduction for each ensemble member
    red = np.zeros((n_t, enkf.n_e))
    for iE in range(enkf.n_e):
        red[:, iE] = (
            enkf.M[iE]["Foreign Reduction [%]"].values[-n_t:] * 1e-2
        )

    # Effective wind speed at turbine rotor:  u_eff = reduction * C_u @ U
    u_eff = red * (C_u @ Vel)    # (n_t, n_e)

    # Actuator-disc Cp with a = 1/3 (Betz optimum used as placeholder)
    a  = 1.0 / 3.0
    Cp = 4.0 * a * (1.0 - a) ** 2

    R = T_D / 2.0   # radii (n_t,)

    P = (
        0.5
        * param_floris.air_den
        * (R ** 2)[:, None]
        * np.pi
        * Cp
        * u_eff ** 3
        * param_floris.eta
        * 1e-6
        * np.cos(yaw_rad) ** param_floris.p_p
    )   # (n_t, n_e)

    enkf = overwrite_power_m(enkf, n_t, P)
    return P, enkf


def overwrite_power_m(enkf, T_nT: int, P: np.ndarray) -> object:
    """Replace the last T_nT power rows in each ensemble's measurement table.

    MATLAB: EnKF_overwritePowerM.m

    Parameters
    ----------
    enkf  : EnKFState
    T_nT  : int       number of turbines
    P     : (T_nT, n_e)  new power values [MW]
    """
    for iE in range(enkf.n_e):
        enkf.M[iE].loc[
            enkf.M[iE].index[-T_nT:], "Power generated [MW]"
        ] = P[:, iE]
    return enkf


# ---------------------------------------------------------------------------
# Average foreign reduction
# ---------------------------------------------------------------------------

def get_ave_foreign_reduction(M: list, n_t: int) -> np.ndarray:
    """Average 'Foreign Reduction [%]' across all ensemble members.

    MATLAB: EnKF_GetAveForeignReduction.m

    Parameters
    ----------
    M   : list[DataFrame]  one DataFrame per ensemble.
    n_t : int              number of turbines.

    Returns
    -------
    r : (n_t,)  mean foreign reduction [%].
    """
    r = np.zeros(n_t)
    for df in M:
        r += df["Foreign Reduction [%]"].values[-n_t:]
    return r / len(M)


# ---------------------------------------------------------------------------
# Mean state
# ---------------------------------------------------------------------------

def get_mean_state(enkf, T, param_floridyn):
    """Compute the mean state across all ensembles and store it in T.

    MATLAB: EnKF_getMeanState.m

    Parameters
    ----------
    enkf         : EnKFState
    T            : TurbineState
    param_floridyn : object  (passed to find_turbine_groups)

    Returns
    -------
    T : TurbineState with states_wf, states_op, states_t, and variance
        fields updated to ensemble means.
    M : DataFrame  measurements from ensemble 0 (placeholder – see MATLAB note).
    """
    if enkf.vel.correct:
        T.states_wf[:, 0] = enkf.states_vel.mean(axis=1)
        T.states_var_vel   = enkf.states_vel.var(axis=1)
    if enkf.dir.correct:
        T.states_wf[:, 1] = enkf.states_dir.mean(axis=1)
        T.states_var_dir   = enkf.states_dir.var(axis=1)
    if enkf.ti.correct:
        T.states_wf[:, 2] = enkf.states_ti.mean(axis=1)

    # OP states: mean of each column across ensembles
    n = enkf.n_states_op
    for iS in range(n):
        T.states_op[:, iS] = enkf.states_op[:, iS::n].mean(axis=1)

    # Turbine states
    # NOTE: MATLAB uses nStatesOP as the step here – preserved faithfully.
    n_step = enkf.n_states_op   # intentional: matches MATLAB (possible bug)
    for iS in range(enkf.n_states_t):
        T.states_t[:, iS] = enkf.states_t[:, iS::n_step].mean(axis=1)

    # Turbine group dependencies (forward model uses these)
    if hasattr(T, "find_turbine_groups"):
        T.dep = T.find_turbine_groups(param_floridyn)

    # MATLAB NOTE: "NEEDS TO BE FIXED TO... MEAN?" – returns ensemble-0
    # measurements as a placeholder.
    M = enkf.M[0]
    return T, M


# ---------------------------------------------------------------------------
# Mean measurements across ensembles
# ---------------------------------------------------------------------------

def get_mean_measurements(enkf) -> tuple[pd.DataFrame, pd.DataFrame,
                                          pd.DataFrame, pd.DataFrame]:
    """Aggregate ensemble measurements into mean, std, min, and max tables.

    MATLAB: EnKF_getMeanMeasurements.m

    Returns
    -------
    mM, stdM, minM, maxM : DataFrames with the same column names as enkf.M[0].
    """
    cols = list(enkf.M[0].columns)
    time_col = cols[0]                    # 'Time [s]'
    data_cols = cols[1:]                  # all other columns

    time_vals = enkf.M[0][time_col].values
    n_rows = len(time_vals)
    n_data = len(data_cols)

    m_arr   = np.zeros((n_rows, 1 + n_data))
    std_arr = np.zeros_like(m_arr)
    min_arr = np.zeros_like(m_arr)
    max_arr = np.zeros_like(m_arr)

    # Time column is the same across all ensembles
    for out in (m_arr, std_arr, min_arr, max_arr):
        out[:, 0] = time_vals

    for c_idx, col in enumerate(data_cols, start=1):
        raw = np.column_stack([df[col].values for df in enkf.M])  # (n_rows, n_e)
        m_arr[:, c_idx]   = raw.mean(axis=1)
        std_arr[:, c_idx] = raw.std(axis=1)
        min_arr[:, c_idx] = raw.min(axis=1)
        max_arr[:, c_idx] = raw.max(axis=1)

    def _to_df(arr):
        return pd.DataFrame(arr, columns=cols)

    return _to_df(m_arr), _to_df(std_arr), _to_df(min_arr), _to_df(max_arr)


# ---------------------------------------------------------------------------
# Wind-field inputs from the validation / measurement source
# ---------------------------------------------------------------------------

def get_wf_inputs(enkf, Sim, T, param_floris) -> tuple[np.ndarray, object]:
    """Query wind speed, direction, and TI from the external measurement source.

    MATLAB: EnKF_GetWFInputs.m

    In the Python context the wind-speed/direction getter functions are provided
    by the OFF/FLORIDyn forward-model package.  This function calls whatever
    is registered in `enkf.wind.get_wind_speed_t`, etc.

    Returns
    -------
    d    : (n_t, 3)  columns [U, phi, TI] at Sim.EndTime.
    enkf : possibly updated (e.g. I&I estimator state).
    """
    # The getters depend on which input model is selected in Wind.
    # Call them for the last time step of the current section.
    sim_time = Sim.EndTime

    U   = enkf.wind.get_wind_speed_t(enkf.wind, np.arange(T.n_t), sim_time)
    phi = enkf.wind.get_wind_dir_t(enkf.wind, np.arange(T.n_t), sim_time)
    TI  = enkf.wind.get_wind_ti_t(enkf.wind, np.arange(T.n_t), sim_time)

    d = np.column_stack([U, phi, TI])   # (n_t, 3)
    return d, enkf


def interpolate_wf_inputs(enkf, Wind, Sim, T) -> tuple[object, object]:
    """Pre-fill Wind.Vel / .Dir / .TI tables for EnKF_InterpTurbine mode.

    MATLAB: EnKF_InterpolateWFInputs.m

    Calls the wind getters for each sub-step in the current EnKF section and
    stores results as time-series tables that the forward model can interpolate.

    Returns
    -------
    enkf, Wind  (both updated in-place).
    """
    n_t = T.n_t
    start_time = Sim.StartTime

    vel_table = np.zeros((enkf.n_s + 1, n_t + 1))
    dir_table = np.zeros((enkf.n_s + 1, n_t + 1))
    ti_table  = np.zeros((enkf.n_s + 1, n_t + 1))

    for iW in range(enkf.n_s + 1):
        sim_time = start_time + iW * Sim.TimeStep

        vel_table[iW, 0] = sim_time
        dir_table[iW, 0] = sim_time
        ti_table[iW, 0]  = sim_time

        vel_table[iW, 1:] = enkf.wind.get_wind_speed_t(
            enkf.wind, np.arange(n_t), sim_time
        )
        dir_table[iW, 1:] = enkf.wind.get_wind_dir_t(
            enkf.wind, np.arange(n_t), sim_time
        )
        ti_table[iW, 1:] = enkf.wind.get_wind_ti_t(
            enkf.wind, np.arange(n_t), sim_time
        )

    Wind.Vel = vel_table
    Wind.Dir = dir_table
    Wind.TI  = ti_table
    return enkf, Wind

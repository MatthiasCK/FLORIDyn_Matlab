"""EnKF pre-processing: initialise ensemble states and noise covariances.

MATLAB original: EnKF_PreProcessing.m
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from .utils import read_cov_matrix


# ---------------------------------------------------------------------------
# Data-structure helpers  (replace MATLAB nested structs)
# ---------------------------------------------------------------------------

@dataclass
class _WindFieldSettings:
    """Per-variable EnKF settings (velocity / direction / TI)."""
    correct: bool = False
    prediction_model: str = "rw"     # 'rw' | 'zoh' | 'interpolate'
    process_noise: float = 0.0
    cut_off_length: float = 1.0
    loc: bool = False

    # Set by preprocessing:
    c_ee: Optional[np.ndarray] = None     # measurement noise covariance
    c_ee_chol: Optional[np.ndarray] = None
    W: Optional[list] = None              # per-ensemble weight matrices


@dataclass
class _OutputSettings:
    """Settings for the model output used as measurement."""
    pow_noise_var: float = 1.0

    # Set by preprocessing:
    c_ee_pow: Optional[np.ndarray] = None
    c_ee_pow_chol: Optional[np.ndarray] = None
    c_ee_pow_r: Optional[np.ndarray] = None
    c_ee_pow_r_chol: Optional[np.ndarray] = None


@dataclass
class _SimInfo:
    """Derived simulation-section info (set by enkf_preprocessing)."""
    sections: int = 0
    sec_dur: float = 0.0
    start_time: float = 0.0


@dataclass
class EnKFState:
    """Container mirroring the MATLAB EnKF struct.

    All array shapes assume n_op OPs per turbine and n_t turbines.

    Attributes
    ----------
    n_e : int       Number of ensemble members.
    n_s : int       Simulation steps per EnKF update interval.
    vel / dir / ti  Per-variable settings (_WindFieldSettings).
    output          Output/measurement noise settings (_OutputSettings).
    sim             Derived simulation-section info (_SimInfo).

    states_vel : (n_op*n_t, n_e)   Ensemble velocity states.
    states_dir : (n_op*n_t, n_e)   Ensemble direction states.
    states_ti  : (n_op*n_t, n_e)   Ensemble TI states.
    states_op  : (n_op*n_t, n_states_op * n_e)  Ensemble OP states.
    states_t   : (n_t, n_states_t * n_e)         Ensemble turbine states.
    n_states_op : int
    n_states_t  : int

    M           : list[DataFrame | None]  One DataFrame per ensemble.
    interaction : list[list[ndarray]]    (n_e, n_t) OP interaction tables.
    output_pow  : (n_t, n_e)            Last power measurement per ensemble.

    weighted_interaction_vel : list[ndarray | None]  Per-ensemble C_vel.
    weighted_interaction_dir : list[ndarray | None]  Per-ensemble C_dir.

    wind        : object  Copy of the Wind struct (set in preprocessing).
    """
    n_e: int = 0
    n_s: int = 0

    vel: _WindFieldSettings = field(default_factory=_WindFieldSettings)
    dir: _WindFieldSettings = field(default_factory=_WindFieldSettings)
    ti:  _WindFieldSettings = field(default_factory=_WindFieldSettings)
    output: _OutputSettings = field(default_factory=_OutputSettings)
    sim: _SimInfo = field(default_factory=_SimInfo)

    states_vel: Optional[np.ndarray] = None
    states_dir: Optional[np.ndarray] = None
    states_ti:  Optional[np.ndarray] = None
    states_op:  Optional[np.ndarray] = None
    states_t:   Optional[np.ndarray] = None
    n_states_op: int = 0
    n_states_t:  int = 0

    M:          list = field(default_factory=list)
    interaction: list = field(default_factory=list)
    output_pow: Optional[np.ndarray] = None

    weighted_interaction_vel: list = field(default_factory=list)
    weighted_interaction_dir: list = field(default_factory=list)

    wind: Any = None


# ---------------------------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------------------------

def enkf_preprocessing(enkf: EnKFState, T, Wind, Sim) -> tuple[EnKFState, Any]:
    """Initialise ensemble states, noise covariances, and Wind prediction mode.

    MATLAB: EnKF_PreProcessing.m

    Modifies `enkf` in-place and returns (enkf, Wind).

    Parameters
    ----------
    enkf : EnKFState   with n_e, n_s, vel/dir/ti settings filled in.
    T    : TurbineState  with states_wf (n_op*n_t, 3), states_op, states_t,
                          n_op, n_t, start_i, names_op, names_t.
    Wind : object        with Vel, Dir, TI sub-structs (input/output).
    Sim  : object        with n_sim_steps, time_step, start_time.

    Returns
    -------
    enkf : EnKFState   (fully initialised)
    Wind : object      (wind prediction mode updated)
    """
    # ---- Simulation sections ------------------------------------------------
    enkf.sim.sections  = max(int(Sim.n_sim_steps / enkf.n_s), 1)
    enkf.sim.sec_dur   = Sim.time_step * enkf.n_s
    enkf.sim.start_time = Sim.start_time

    n_t  = T.n_t
    n_op = T.n_op

    # ---- Velocity ensemble states ------------------------------------------
    if enkf.vel.correct:
        enkf.states_vel = np.tile(T.states_wf[:, 0:1], (1, enkf.n_e))

        if enkf.vel.c_ee is None:
            data = np.loadtxt("WindVelCovariance.csv", delimiter=",")
        else:
            data = enkf.vel.c_ee
        enkf.vel.c_ee, enkf.vel.c_ee_chol = read_cov_matrix(data, n_t)

        # Power measurement noise
        (enkf.output.c_ee_pow,
         enkf.output.c_ee_pow_chol) = read_cov_matrix(
            enkf.output.pow_noise_var, n_t
        )
        pow_r_data = np.loadtxt("WindPowRootCovariance.csv", delimiter=",")
        (enkf.output.c_ee_pow_r,
         enkf.output.c_ee_pow_r_chol) = read_cov_matrix(pow_r_data, n_t)

        # Perturb initial ensemble
        rng = np.random.default_rng()
        for iE in range(enkf.n_e):
            noise = rng.standard_normal((n_op, n_t)) @ enkf.vel.c_ee_chol
            enkf.states_vel[:, iE] += noise.ravel(order="F")

    # ---- Direction ensemble states -----------------------------------------
    if enkf.dir.correct:
        enkf.states_dir = np.tile(T.states_wf[:, 1:2], (1, enkf.n_e))

        if enkf.dir.c_ee is None:
            data = np.loadtxt("WindDirCovariance.csv", delimiter=",")
        else:
            data = enkf.dir.c_ee
        enkf.dir.c_ee, enkf.dir.c_ee_chol = read_cov_matrix(data, n_t)

        rng = np.random.default_rng()
        for iE in range(enkf.n_e):
            noise = rng.standard_normal((n_op, n_t)) @ enkf.dir.c_ee_chol
            enkf.states_dir[:, iE] += noise.ravel(order="F")

    # ---- TI ensemble states ------------------------------------------------
    if enkf.ti.correct:
        enkf.states_ti = np.tile(T.states_wf[:, 2:3], (1, enkf.n_e))

        data = np.loadtxt("WindTICovariance.csv", delimiter=",")
        enkf.ti.c_ee, enkf.ti.c_ee_chol = read_cov_matrix(data, n_t)

        rng = np.random.default_rng()
        for iE in range(enkf.n_e):
            noise = rng.standard_normal((n_op, n_t)) @ enkf.ti.c_ee_chol
            enkf.states_ti[:, iE] += noise.ravel(order="F")

    # ---- OP and turbine states ---------------------------------------------
    enkf.n_states_op = len(T.names_op)
    enkf.n_states_t  = len(T.names_t)

    # Tile across ensembles: (n_op*n_t, n_states * n_e)
    enkf.states_op = np.tile(T.states_op, (1, enkf.n_e))
    enkf.states_t  = np.tile(T.states_t,  (1, enkf.n_e))

    # ---- Measurements & interactions ---------------------------------------
    enkf.M                       = [None] * enkf.n_e
    enkf.interaction             = [[None] * n_t for _ in range(enkf.n_e)]
    enkf.output_pow              = np.zeros((n_t, enkf.n_e))
    enkf.weighted_interaction_vel = [None] * enkf.n_e
    enkf.weighted_interaction_dir = [None] * enkf.n_e

    # ---- Store reference wind and update Wind prediction modes -------------
    enkf.wind = Wind

    # Helper: set wind prediction mode string on Wind object
    def _set_input_mode(wind_obj, field: str, mode: str, chol_sig=None):
        """Mutate Wind.<Vel|Dir|TI> to select ensemble prediction model."""
        attr = f"input_{field.lower()}"
        # Remove the raw time-series if switching to a stochastic model
        if mode == "rw":
            if hasattr(wind_obj, field):
                delattr(wind_obj, field)
            setattr(wind_obj, attr, f"EnKF_RW")
            sub = getattr(wind_obj, field.lower(), None)
            if sub is None:
                # Create a small namespace
                import types; sub = types.SimpleNamespace()
                setattr(wind_obj, field.lower(), sub)
            sub.chol_sig = chol_sig
        elif mode == "zoh":
            setattr(wind_obj, attr, "EnKF_ZOH")
            setattr(wind_obj, field.lower(), -1)
        elif mode == "interpolate":
            setattr(wind_obj, attr, "EnKF_InterpTurbine")
            times = np.arange(enkf.n_s + 1) * Sim.time_step + enkf.sim.start_time
            data  = np.zeros((enkf.n_s + 1, n_t + 1))
            data[:, 0] = times
            setattr(wind_obj, field.lower(), data)

    if enkf.vel.correct:
        _set_input_mode(Wind, "Vel", enkf.vel.prediction_model.lower(),
                        enkf.vel.c_ee_chol)
        Wind.pertubation_vel        = True
        Wind.pertubation_vel_sigma  = enkf.vel.process_noise
    else:
        Wind.pertubation_vel = False

    if enkf.dir.correct:
        _set_input_mode(Wind, "Dir", enkf.dir.prediction_model.lower(),
                        enkf.dir.c_ee_chol)
        Wind.pertubation_dir        = True
        Wind.pertubation_dir_sigma  = enkf.dir.process_noise
    else:
        Wind.pertubation_dir = False

    if enkf.ti.correct:
        _set_input_mode(Wind, "TI", enkf.ti.prediction_model.lower(),
                        enkf.ti.c_ee_chol)
        Wind.pertubation_ti        = True
        Wind.pertubation_ti_sigma  = enkf.ti.process_noise
    else:
        Wind.pertubation_ti = False

    return enkf, Wind

"""FLORIDyn Ensemble Kalman Filter – Python translation.

This package is a direct translation of the MATLAB EnKF implementation in
EnsembleKalmanFilter/ and the CLC_EnKF.m update script.

Module overview
---------------
utils.py            – ang_sowfa2world, read_cov_matrix, gaspari_and_cohn_1999
basic_functions.py  – assign/store ensemble states, calc_state_cov,
                      calc_kalman_gain, dist_ops
preprocessing.py    – enkf_preprocessing  (EnKF_PreProcessing.m)
projection.py       – project_onto_true_state, project_onto_ensemble_state,
                      calc_c_u_c_phi
measurements.py     – calc_power, overwrite_power_m, get_ave_foreign_reduction,
                      get_mean_measurements, get_wf_inputs
enkf_update.py      – enkf_update_step  (the main assimilation cycle)

Integration with OFF
--------------------
The forward model (FLORIDynCL in MATLAB, OFF in Python) is passed as a
callable to `enkf_update_step`.  Its signature must be::

    T, M = forward_model(T, wind, sim, con, vis, param_floridyn, param_floris)

where T is a TurbineState, M is a pandas DataFrame with columns:
  'Time [s]', 'Foreign Reduction [%]', 'Added turbulence [%]',
  'Effective Wind Speed [ms^-1]', 'Free Wind Speed [ms^-1]', 'Power generated [MW]'

Reference
---------
Evensen, G. (2009). Data Assimilation – The Ensemble Kalman Filter (2nd ed.).
Springer. DOI: 10.1007/978-3-642-03711-5
"""
from .utils import ang_sowfa2world, read_cov_matrix, gaspari_and_cohn_1999
from .basic_functions import (
    assign_ensemble_states,
    store_ensemble_states,
    calc_state_cov,
    calc_kalman_gain,
    dist_ops,
)
from .preprocessing import enkf_preprocessing
from .projection import (
    project_onto_true_state,
    project_onto_ensemble_state,
    calc_c_u_c_phi,
    get_weights_t,
)
from .measurements import (
    calc_power,
    overwrite_power_m,
    get_ave_foreign_reduction,
    get_mean_measurements,
    get_wf_inputs,
    interpolate_wf_inputs,
)
from .enkf_update import enkf_update_step

# EnKF Python – Integration Notes for the Handover

This document explains what is translated directly, what still needs wiring
to OFF, and where the key design decisions were made.

---

## What is in this package

| Python file | MATLAB original(s) | Status |
|---|---|---|
| `utils.py` | `angSOWFA2world.m`, `readCovMatrix.m`, `GaspariAndCohn1999.m` | Complete |
| `basic_functions.py` | `EnKF_AssignEnStates.m`, `EnKF_StoreEnStates.m`, `EnKF_CalcStateCov.m`, `EnKF_CalcKalmanGain.m`, `EnKF_distOPs.m` | Complete |
| `preprocessing.py` | `EnKF_PreProcessing.m` | Complete |
| `projection.py` | `EnKF_projectOntoTrueState.m`, `EnKF_projectOntoEnsembleState.m`, `EnKF_calcC_uC_phi.m`, `getWeightsT.m` | Complete |
| `measurements.py` | `EnKF_calcPower.m`, `EnKF_overwritePowerM.m`, `EnKF_GetAveForeignReduction.m`, `EnKF_getMeanMeasurements.m`, `EnKF_getMeanState.m`, `EnKF_GetWFInputs.m`, `EnKF_InterpolateWFInputs.m` | Complete |
| `enkf_update.py` | `CLC_EnKF.m`, correction block in `main_EnKF_base.m` | Complete |

Not translated (OFF already handles these):
- All of `FLORIDynCL/` (forward model)
- `FLORIS/Gaussian/` (wake model)
- `WindField/` (wind input models)
- `Correction/` (state correction plugins)
- `Controller/` (yaw strategies)
- `Visualization/` (plotting)

---

## Three things you must wire to OFF

### 1. The forward model (`forward_model` argument)

`enkf_update_step` takes a callable:

```python
T, M = forward_model(T, Wind, Sim, Con, Vis, param_floridyn, param_floris)
```

In OFF this is probably `off_farm.run(...)`.  `M` must be a pandas DataFrame
with these column names (matching the MATLAB measurement table):

```
'Time [s]', 'Foreign Reduction [%]', 'Added turbulence [%]',
'Effective Wind Speed [ms^-1]', 'Free Wind Speed [ms^-1]', 'Power generated [MW]'
```

### 2. Wind-field getters on `enkf.wind`

`measurements.get_wf_inputs` calls three functions expected on the wind
object:

```python
enkf.wind.get_wind_speed_t(wind, turbine_indices, sim_time)  -> (n_t,)
enkf.wind.get_wind_dir_t(wind, turbine_indices, sim_time)    -> (n_t,)
enkf.wind.get_wind_ti_t(wind, turbine_indices, sim_time)     -> (n_t,)
```

These correspond to the MATLAB plugin functions in `WindField/`.
In OFF you may already have equivalent getters; just attach them to the
wind object or wrap them.

### 3. TurbineState fields

The Python `T` object must expose these attributes (mirroring the MATLAB `T`
struct):

| Attribute | Shape | Description |
|---|---|---|
| `n_t` | scalar | number of turbines |
| `n_op` | scalar | number of OPs per turbine |
| `states_wf` | (n_op\*n_t, 3) | wind-field states [U, phi, TI] |
| `states_op` | (n_op\*n_t, n_states_op) | OP spatial states |
| `states_t` | (n_t, n_states_t) | turbine states (col 1 = yaw angle [deg]) |
| `start_i` | (n_t,) int | 0-based index of each turbine's inlet OP |
| `pos_base` | (n_t, 2) | turbine base positions [m] |
| `D` | (n_t,) | rotor diameters [m] |
| `names_op` | list[str] | OP state names |
| `names_t` | list[str] | turbine state names |
| `dep` | list[list] | upstream turbine dependencies |
| `int_ops` | list[ndarray] | OP interaction indices |
| `weight` | list[ndarray] | OP interaction weights |
| `c_vel` | (n_t, n_op\*n_t) | (optional) weighted C matrix for velocity |
| `c_dir` | (n_t, n_op\*n_t) | (optional) weighted C matrix for direction |

---

## Indexing convention change

**MATLAB is 1-based; Python is 0-based.**

All `iE` (ensemble index) and `start_i` (turbine-inlet OP index) values
in this package are **0-based**.  When you compare with the MATLAB code,
subtract 1 from MATLAB indices.

---

## Known issue preserved from MATLAB

In `measurements.get_mean_state` (→ `EnKF_getMeanState.m`), the loop that
averages turbine states uses `n_states_op` as the stride instead of
`n_states_t`.  This appears to be a bug in the original MATLAB code.
The Python code replicates this behaviour and marks it with a comment.

---

## Covariance CSV files

`enkf_preprocessing` loads three CSV files from the working directory when
the corresponding covariance is not set directly on `enkf.vel.c_ee` etc.:

- `WindVelCovariance.csv`
- `WindDirCovariance.csv`
- `WindTICovariance.csv`
- `WindPowRootCovariance.csv`

These must contain either a scalar, a 1×n_t row, or an n_t×n_t matrix.
See `utils.read_cov_matrix` for the parsing rules.

---

## Quick-start example

```python
import numpy as np
from EnKF_Python import EnKFState, _WindFieldSettings, _OutputSettings
from EnKF_Python import enkf_preprocessing, enkf_update_step

# --- Build EnKF settings (mirrors EnKF_settings.m) -------------------------
enkf = EnKFState(
    n_e=50,
    n_s=10,
)
enkf.vel = _WindFieldSettings(
    correct=True,
    prediction_model="rw",
    process_noise=0.1,
    cut_off_length=500.0,
    loc=True,
)
enkf.dir = _WindFieldSettings(
    correct=True,
    prediction_model="rw",
    process_noise=1.0,
    cut_off_length=500.0,
    loc=True,
)
enkf.output = _OutputSettings(pow_noise_var=0.01)

# --- Initialise ensembles ---------------------------------------------------
enkf, Wind = enkf_preprocessing(enkf, T, Wind, Sim)

# --- Main loop (mirrors main_EnKF_base.m) -----------------------------------
for iS in range(enkf.sim.sections):
    Sim.StartTime   = enkf.sim.start_time + iS * enkf.sim.sec_dur
    Sim.EndTime     = enkf.sim.start_time + (iS + 1) * enkf.sim.sec_dur
    Sim.n_sim_steps = enkf.n_s

    enkf = enkf_update_step(
        enkf, T, Wind, Sim, Con, Vis,
        param_floridyn, param_floris,
        pow_sowfa,          # measured power from LES
        forward_model,      # your OFF wrapper
    )
```

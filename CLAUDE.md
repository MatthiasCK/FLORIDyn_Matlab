# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

FLORIDyn 3.0 is a MATLAB-based dynamic wind farm wake model for model-based wind farm flow control. It simulates wakes using a Gaussian centerline model (FLORIS) and propagates Observational Particles (OPs) through the farm. Tested on MATLAB R2023a; requires the **Optimization Toolbox** and **Parallel Computing Toolbox**.

A Python port lives in [OFF](https://github.com/TUDelft-DataDrivenControl/OFF). A Julia port is at [FLORIDyn.jl](https://github.com/ufechner7/FLORIDyn.jl).

## Running simulations

All entry points are scripts at the repo root. Set `pathToSimulation` to a folder name inside `Simulations/`, then run the script.

| Script | Purpose |
|---|---|
| `main.m` | Open-loop FLORIDyn simulation |
| `main_Control_V0_2.m` | Yaw control simulation |
| `main_EnKF_base.m` / `main_EnKF_CDC_*.m` | EnKF state estimation variants |
| `CLC_main.m` | Full closed-loop control (EnKF + MPC, runs `CLC_init` then loop) |

Example: to run the 9-turbine case, set `pathToSimulation = '2021_9T_Data'` in `main.m` and run it.

`addPaths.m` is always the first call — it resets the MATLAB path via `restoredefaultpath` and re-adds all module directories plus the chosen simulation folder.

## Simulation folder structure

Each case in `Simulations/<case_name>/` is self-contained:

- `setup.mlx` — primary settings (wind, visualization, simulation, control); **start here to understand or change a case**
- `turbineArrayProperties.m` — turbine positions
- `parameterFLORIS.m` — FLORIS wake model parameters
- `parameterFLORIDyn.m` — FLORIDyn OP parameters (number of OPs, search area, TWF model)
- `addFLORISPaths.m` — adds the correct `FLORIS/` submodule to path
- `clc_settings.mlx` — closed-loop MPC settings (CLC cases only)
- `EnKF_settings.m` — Ensemble Kalman Filter settings (CLC/EnKF cases only)

Results are written to `Simulations/<case_name>/Results/`.

## Core data structures

All functions pass these structs by convention:

- `T` — turbine and OP states; `T.States_OP` (OP positions/velocities), `T.States_WF` (wind field states per OP), `T.nT` (number of turbines)
- `Wind` — ambient wind field data (speed, direction, TI time series)
- `Sim` — simulation parameters (time step, start/end time, initialization mode)
- `Con` — controller settings
- `Vis` — visualization settings
- `paramFLORIDyn` — OP count, search area deltas, TWF model choice
- `paramFLORIS` — Gaussian wake parameters, air density

## Architecture: plugin-style selection via `addpath`

Three module families use the same function name across different subdirectories; `setup.mlx` selects the active implementation by calling `addpath` on the right subfolder:

**`WindField/`** — `getWindSpeedT`, `getWindDirT`, `getWindTiT`, `getWindShearT`  
Variants: `Velocity_Constant`, `Velocity_Interpolation`, `Velocity_InterpTurbine`, `Velocity_EnKF_InterpTurbine`, `Velocity_I_and_I`, `Velocity_RW_with_Mean`, etc. Same pattern for `Direction_*`, `TI_*`, `Shear_*`.

**`Controller/`** — `getYaw`  
Variants: `Yaw_Constant`, `Yaw_InterpTurbine`, `Yaw_SOWFA`.

**`Correction/`** — `correctVel`, `correctDir`, `correctTi`  
Variants: `Velocity_None`, `Velocity_Influence`, `Velocity_wGaspariAndCohn`, same for `Direction_*` and `TI_*`.

Adding a new wind field model, controller, or correction scheme means creating a new subfolder with the appropriate function name and adding `addpath` for it in `setup.mlx`.

## Key modules

- **`FLORIDynCL/`** — core simulation engine: `FLORIDynCL.m` (main loop), `prepareSimulation.m`, `initSimulation.m`, `iterateOPs` (OP propagation), `getWeights.m` / `getWeights_Par.m`
- **`FLORIS/Gaussian/`** — steady-state Gaussian wake model: `runFLORIS.m`, `CalcCt.m`, `getPower.m`, `Centerline.m`, `getUadv.m`
- **`EnsembleKalmanFilter/`** — EnKF implementation: `EnKF_PreProcessing.m`, `EnKF_projectOntoTrueState.m`, `EnKF_projectOntoEnsembleState.m`, `EnKF_calcC_uC_phi.m`
- **`ClosedLoopControl/`** — MPC utilities: `calcT.m`, `calcT2.m`, `calcTimes.m`
- **`Visualization/`** — plotting functions; `Colormaps/` contains custom colormaps (viridis, mako, etc.)
- **`SOWFATools/`** — utilities to import/process SOWFA LES output for closed-loop validation

## Creating a new simulation case

Copy an existing case folder (e.g., `2021_9T_Data`) and modify:
1. `turbineArrayProperties.m` — turbine layout
2. `setup.mlx` — wind conditions, time horizon, which WindField/Controller/Correction plugins to use
3. `parameterFLORIS.m` / `parameterFLORIDyn.m` — model parameters
4. Place wind data CSV files in the case folder (if missing, the code auto-generates them)

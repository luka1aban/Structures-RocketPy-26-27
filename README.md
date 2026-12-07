# SARP RocketPy

RocketPy flight models for SARP's 2026-27 vehicles, used by Structures for trajectory, wind and
angle-of-attack inputs to the flight loads.

| Vehicle | Competition | Motor | Folder |
|---|---|---|---|
| **Sockeye** | IREC (solid) | SARP O6160 | `Sockeye/` |
| **Steelhead** | FAR-OUT, FAR on June 1 (liquid) | SARP N2O/ethanol, lower and upper thrust bounds | `Steelhead/` |

Each model is matched to a pinned OpenRocket file (run the model file to print the comparison). The Monte Carlos add
wind, gusts and build errors on top to estimate the design angle of attack at max q.

> **Hand-calc grade, not sign-off.** These are first-order loads inputs from a rigid-body,
> quasi-steady sim. Anything flight-critical still needs proper analysis and design-review
> sign-off. Values marked `PLACEHOLDER` in the code are not measured data.

## Setup

Requires Python 3.10 or newer (RocketPy 1.13). The team runs Python 3.14 on macOS.

```bash
bash setup_venv.sh            # both vehicles (or: sockeye | steelhead)
bash setup_venv.sh steelhead --rebuild   # wipe and recreate one vehicle's environment
```

Each vehicle gets its own `.venv` and Jupyter kernel ("Sockeye (RocketPy)" and "Steelhead (RocketPy)").
Packages install from `<Vehicle>/requirements.lock.txt`, so everyone runs identical versions. The script
ends with a smoke test that flies the deterministic model against OpenRocket.

In VS Code: **File > Open Workspace from File > `SARP-RocketPy.code-workspace`**. It opens three
folders (Sockeye, Steelhead, shared scripts), each with its own interpreter and Jupyter kernel.

> **Notebooks are not in the repo yet.** The Jupyter write-ups (`00_summary.ipynb`,
> `<Vehicle>/notebooks/`) are git-ignored for now and live in the Structures team folder. Everything
> below runs without them.

Windows: run `setup_venv.sh` in WSL or Git Bash.

## Layout

```
.
├── setup_venv.sh                 per-vehicle venv + Jupyter kernel + smoke test
├── SARP-RocketPy.code-workspace
├── misalignment.py               build-error model shared by both Monte Carlos
├── misalignment_check.py         hand-calc checks of misalignment.py (run before trusting an MC)
├── ork.py                        .ork reader, vendored from LoadsSolver/sarp_loads (used by ork_fit.py)
├── openrocket/                   the .ork files the models were matched to (pinned copies)
├── Sockeye/
│   ├── sockeye.py                deterministic model: env, motor, rocket (import these)
│   ├── mc_wind_aoa.py            wind + gust + build-error Monte Carlo
│   ├── gust_sweep.py             single 1-cosine gust swept over time, size, strength
│   ├── data/                     thrust, drag (OpenRocket, RASAero), component masses
│   ├── results/                  script outputs (git-ignored, created on run)
│   └── archive/                  superseded script kept for reference
└── Steelhead/
    ├── steelhead.py              deterministic model, two motor cases (STEELHEAD_CASE=lower|upper)
    ├── ork_fit.py                backs steelhead.py's mass/inertia/thrust/Cd out of the .ork
    ├── far_climatology.py        ERA5 June wind + atmosphere at FAR (cached in data/)
    ├── mc_wind_aoa.py            same Monte Carlo as Sockeye, FAR site and ERA5 wind
    ├── data/                     thrust curves, .rse engine files, ERA5 cache
    └── results/                  script outputs (git-ignored, created on run)
```

The two vehicles share the same structure, and `mc_wind_aoa.py` is the same method in both. Differences:
site and mean-wind source (Sockeye: uniform 0-20 mph envelope; Steelhead: ERA5 FAR climatology), gust
amplitude (Sockeye: NASA 9 m/s placeholder; Steelhead: 30 mph FAR-OUT requirement), number of runs
and the list of airframe joints.

## Running

From inside a vehicle folder:

```bash
cd Steelhead
.venv/bin/python steelhead.py                     # deterministic flight vs OpenRocket
STEELHEAD_CASE=upper .venv/bin/python steelhead.py
.venv/bin/python mc_wind_aoa.py                   # Monte Carlo (gusts + build errors)
.venv/bin/python mc_wind_aoa.py --help            # all options
.venv/bin/python ../misalignment_check.py steelhead
```

Same for `Sockeye/` with `sockeye.py`, plus `gust_sweep.py`.

To use a model in other code: `from steelhead import env, motor, rocket` (or `sockeye`).

## Conventions

- **Units:** RocketPy is SI internally. Config blocks and outputs meant for the loads sheets are
  in US units (ft, ft/s, psi, deg, in). Each file says which.
- **Coordinates:** metres from the nose tip, `nose_to_tail`, same as OpenRocket.
- **Results:** the repo holds model code and model input data only. Everything the scripts write
  to `<Vehicle>/results/` (Monte Carlo summaries, reports and logs, sweeps, plots) is git-ignored;
  the scripts create it when they run. The notebooks read those results, so run the vehicle's
  Monte Carlo before opening them.

## When the OpenRocket file changes

1. Put the new `.ork` in `openrocket/` (and in the team Drive OpenRocket folder, per the
   FAR-OUT Simulation Changelog).
2. Steelhead: `cd Steelhead && .venv/bin/python ork_fit.py "../openrocket/<file>.ork"`, then copy the
   printed values into `CASES` in `steelhead.py`. Sockeye: update `sockeye.py` by hand.
3. Run the model file and check the OpenRocket comparison table (the vehicle's notebook 01, in the
   team folder, also checks every value against the `.ork`).
4. Re-run the Monte Carlo.

## Dependencies and versions

RocketPy is pinned at **1.13.0**. Steelhead stays frozen until the flight-loads analysis is signed
off. RocketPy 1.14.0 changes how `StochasticRocket` seeds its random draws, and
`misalignment.py` builds on that class. So upgrading needs a re-run of `misalignment_check.py`
and expect different Monte Carlo draws. To upgrade a vehicle: bump the pin in `requirements.txt`,
delete `requirements.lock.txt`, run `bash setup_venv.sh <vehicle> --rebuild`.

## Known open items

- `Steelhead/steelhead.py` models the engine as a `GenericMotor` (fixed propellant CG). Conversion to
  RocketPy's `LiquidMotor` (concentric piston tank) is planned. It needs per-propellant mass-flow
  histories and internal tank geometry from Propulsion.
- Add the notebooks (currently git-ignored). When they go in, also un-ignore the two inputs only
  they use: `Sockeye/data/2026-2027 IREC Rocket Info Tracker.xlsx` and
  `openrocket/10.26.26 Steelhead Assembly.ork` (see `.gitignore`).
- `Sockeye/sockeye.py` is the OpenRocket port (OpenRocket drag). The from-scratch model with RASAero
  drag is still in a notebook (Sockeye notebook 03).
- `ork.py` is a copy of `LoadsSolver/sarp_loads/ork.py`. If that changes, copy it again.

## Data credits

Steelhead wind climatology: ERA5 reanalysis via the Open-Meteo historical weather API, CC BY 4.0.
Credit "Open-Meteo.com, ERA5 (Copernicus Climate Change Service)" when you show these numbers.

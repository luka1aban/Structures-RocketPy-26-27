"""
Steelhead at FAR - Monte Carlo over wind, gusts AND manufacturing asymmetries to estimate the
maximum angle of attack (AoA).

Same method as Sockeye/mc_wind_aoa.py, with two changes:
  1. Site: FAR (Mojave Desert, CA) instead of the OpenRocket sim's site. Pad elevation, temperature
     and pressure come from the ERA5 climatology in far_climatology.py, not from steelhead.env.
  2. Mean wind: drawn from real June launch-window hours at FAR (ERA5, June 1 +/- 7 days, 2005-2025),
     not from the Tripoli 0-20 mph uniform envelope. WIND_SOURCE = "envelope" switches back to the
     Sockeye envelope for a like-for-like comparison.

What varies: the WIND (below) and, unless --no-misalign, the BUILD ERRORS: thrust misalignment angle,
CG lateral offset and per-panel fin cant, drawn fresh each run (see ../misalignment.py for the model
and MISALIGN_SPEC below for the 1-sigma values: assumed 3-sigma tolerances, not measurements). Mass
properties, motor, rail and aero are otherwise the deterministic OpenRocket-matched model from
steelhead.py. With misalignment on, the fin set is flown as 4 individual panels (RocketPy's
individual-fin model) so that uneven cant gives a side force, not only roll.

The misalignment draws use their own random stream: run k gets the same wind with or without
misalignment, so a misaligned run can be compared one-to-one with the wind-only run of the same seed.
--calm --gusts none isolates the asymmetry response (Hoult's thrust/CG/fin terms, no wind), and its
planar 1-sigma AoA is what BENDIT7 takes as an input.

Wind model, per run, horizontal (east, north) wind vs altitude h above ground:

    W(h) = mean(h) + turbulence(h) + discrete_gust(h)

  mean        W_ref * shape(h) along the hour's direction. WIND_SOURCE = "era5": one ERA5 hour is
              drawn per run (bootstrap), giving W_ref = its 10 m wind, its direction, and its
              10-100 m shear exponent a = ln(W100/W10)/ln(10). shape = (h/10 m)^a up to 100 m,
              then (h/100 m)^ALPHA above (ERA5 here has no levels above 100 m, so the textbook
              1/7 carries the profile from 100 m to apogee). Hours with sustained 10 m wind over
              W_MAX_FPS are dropped: no launch in those.
  turbulence  Dryden continuous turbulence, MIL-HDBK-1797 / MIL-F-8785C low-altitude model:
                sigma_u = sigma_v = 0.1 * W20 / (0.177 + 0.000823 h)^0.4      (h, W20 in ft, ft/s)
                L_u = L_v = h / (0.177 + 0.000823 h)^1.2
              W20 = this run's mean wind at 20 ft. Longitudinal (along mean wind) and lateral
              components are generated as first-order Gauss-Markov processes in ALTITUDE with
              correlation exp(-dh / L). That is the Dryden longitudinal form; the Dryden lateral
              spectrum is second-order, so the lateral component here is an approximation.
              1000-2000 ft: L ramps to 1750 ft. Above 1000 ft, sigma is held at the 1000 ft value
              (0.1 * W20). MIL's high-altitude intensities come from exceedance charts that are not
              implemented here.
  discrete    One "1-cosine" gust (NASA MSFC launch-vehicle discrete gust shape):
                g(x) = A/2 * (1 - cos(pi x / d)),  0 <= x <= 2d,  x = h - h_start
              random horizontal direction, half-width d and centre altitude drawn per run. The
              centre is drawn over the band where q >= Q_FRAC * qmax on the nominal ascent, from
              the pad up, so it can land at rail exit or at max q.

WHY ALTITUDE, NOT TIME: RocketPy's wind is a function of altitude only. Gusts are therefore a
"frozen" field the rocket climbs through. That is the standard way launch-vehicle ascent wind
profiles carry embedded gusts. It does NOT capture a gust that arrives while the rocket is
still on the rail, at a height it has already passed.

How it enters RocketPy: `GustyEnvironment` subclasses `StochasticEnvironment`. Each call to
`create_object()` (once per Monte Carlo run) builds a new tabulated wind_velocity_x/y profile.

Units: the CONFIG and all outputs are US customary: ft, ft/s, psi (q*alpha in psi*deg). CSV
columns carry their unit (_ft, _fps, _psi, _psideg). Internally SI, since RocketPy is SI.

Outputs (results/mc_wind_aoa_<gusts>[_envelope][_calm][_misalign]/):
    steelhead_wind.inputs.txt / .outputs.txt / .errors.txt RocketPy MonteCarlo logs
    summary.csv                                             one row per run, all metrics
    distributions.png, rail_exit_aoa.png, qalpha_vs_gust_alt.png   plots

    misalignment.png                                       AoA vs build errors, roll/pitch ratio

Usage (from Steelhead/, with Steelhead's .venv):
    .venv/bin/python mc_wind_aoa.py                         # --gusts both + misalignment, ERA5 wind
    .venv/bin/python mc_wind_aoa.py --gusts turb --n 1000
    .venv/bin/python mc_wind_aoa.py --wind-source envelope  # Tripoli 0-20 mph envelope
    .venv/bin/python mc_wind_aoa.py --no-misalign           # wind only, as before 2026-11-29
    .venv/bin/python mc_wind_aoa.py --calm --gusts none     # build errors only, no wind
    add --parallel to use all cores (needs `pip install multiprocess`)

LIMITS - read before using a number from this for design:
  * Mean wind is ERA5 climatology (a ~31 km grid, see far_climatology.py LIMITS), for a
    PLACEHOLDER launch window of 07:00-12:00 local. The profile above 100 m and the discrete-gust
    amplitude are assumptions / borrowed criteria (see CONFIG). Percentiles depend on them.
  * The misalignment 1-sigma values are ASSUMED 3-sigma tolerances (CG 0.5 in, fin cant 0.5 deg) and
    Knauber's professional-motor thrust figure, not Steelhead measurements. The asymmetry part of the
    AoA scales roughly linearly with them.
  * Frozen-in-altitude gusts and applying horizontal-flight turbulence spectra along a vertical
    path are approximations. Validate against flight data (e.g. the load-cell bulkhead) when possible.
  * AoA and q*alpha are first-order load inputs. Flight-critical structure still needs its own load
    cases, margins and review sign-off.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

if "ipykernel" not in sys.modules:   # headless when run as a script; inline plots in Jupyter
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rocketpy import Environment, Flight, Function, MonteCarlo
from rocketpy.rocket.aero_surface import FreeFormFins, NoseCone, Tail
from rocketpy.stochastic import (
    StochasticEnvironment,
    StochasticFlight,
    StochasticNoseCone,
    StochasticParachute,
    StochasticRocket,
    StochasticTail,
)
from rocketpy.stochastic.stochastic_model import StochasticModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))   # shared RocketPy/ scripts
import steelhead  # noqa: E402  (deterministic motor/rocket matched to OpenRocket)
import far_climatology as clim  # noqa: E402  (ERA5 June wind + atmosphere at FAR)
import misalignment as MIS  # noqa: E402  (manufacturing asymmetries, shared with Sockeye)

FT = 0.3048                        # m per ft
FPS = 1 / FT                       # (m/s) -> (ft/s)
PSI = 6894.757                     # Pa per psi

# =============================================================================== CONFIG
N_SIMS = 1000
SEED = 2027
PARALLEL = False
GUSTS = "both"                     # "none" | "turb" | "discrete" | "both"   (CLI: --gusts)
WIND_SOURCE = "era5"               # "era5" = FAR June climatology | "envelope" = Sockeye's uniform 0-20 mph
LAUNCH_YEAR = 2027                 # only labels the RocketPy Environment date (June 1, see far_climatology.py)
MISALIGN = True                    # draw build errors each run (CLI: --no-misalign turns off)
CALM = False                       # True: zero mean wind (CLI: --calm). With GUSTS="none": no wind at all

# --- manufacturing asymmetries (model: ../misalignment.py) ------------------------------------
# 1-sigma values, zero-mean Gaussian, per plane (thrust, CG) or per fin (cant). Set 2026-11-29 from
# 3-sigma ASSUMPTIONS, not measurements of Steelhead:
#   CG lateral offset   0.5 in 3-sigma -> 0.167 in      CG balance spec (Luka, 2026-11-29; was 1 in)
#   fin cant error      0.5 deg 3-sigma -> 0.167 deg    team fin cant spec (Luka, set from paired sweep)
#   joint tilt          0.25 deg 3-sig -> 0.0833 deg per joint (team resonance calculator's joint angle)
#   thrust angle        0.25 deg 3-sig -> 0.0833 deg    Knauber, "Thrust Misalignments of Fixed-Nozzle Solid
#                                                       Rocket Motors", JSR 33(6), 1996: "most upper stage solid
#                                                       rocket motors are designed to have less than a 0.25-deg
#                                                       thrust misalignment" (taken here as 3-sigma per plane).
#                                                       His tighter figure: < 0.15 deg 3-sigma for specially
#                                                       controlled motors. Professional motors; copy in team Drive.
# Knauber's data are for SOLID motors; for Steelhead's liquid engine the value stands in for engine-mount
# and chamber/nozzle alignment until those are measured.
# Replace with measurements when available: fin cant surveyed per panel at several span stations,
# CG offset from a roller balance, nozzle/mount runout (and hydrotest case distortion, Knauber's largest source).
MISALIGN_SPEC = MIS.Spec(
    sigma_thrust_angle_deg=0.25 / 3,              # 0.083 deg per plane   Knauber 1996, 0.25 deg as 3-sigma
    sigma_cg_offset_in=0.5 / 3,                   # 0.167 in per plane    0.5 in 3-sigma (CG balance spec)
    sigma_fin_cant_deg=0.5 / 3,                   # 0.167 deg per fin     0.5 deg 3-sigma (fin cant spec)
    mean_fin_cant_deg=0.0,                        # steelhead.py has no deliberate cant
    lever_arm_at="burnout",                       # nozzle->CG distance used for the thrust angle
    # Joints between nose and fin can, from the OpenRocket section breaks (stations from nose tip).
    # Confirmed as real joints by Luka 2026-11-29 (on 10.26.26); stations updated to "11.23.26 Steelhead.ork"
    # on 2026-11-30 (same six breaks). Only the number of joints enters the model (sigma x sqrt(N)).
    # 0.25 deg 3-sigma per joint: the joint angle in the team's Pitch-Roll Resonance calculator.
    joint_tilt_sigma_deg={
        "nose cone / AV arming ring (26 in)": 0.25 / 3,
        "AV arming ring / upper body tube (33 in)": 0.25 / 3,
        "upper body tube / deployable cover (57 in)": 0.25 / 3,
        "deployable cover / lower body tube (68 in)": 0.25 / 3,
        "lower body tube / piston tank (89 in)": 0.25 / 3,
        "piston tank / fin can (110.6 in)": 0.25 / 3,
    },
    source="assumed 3σ tolerances: CG 0.5 in, fin cant 0.5°, thrust 0.25° (Knauber 1996), joints 0.25° each",
)

# UNITS: this config and every output (CSV, report, plots) are US customary: ft, ft/s, psi.
# CSV columns carry the unit in their name (_ft, _fps, _psi, _psideg). Internally everything is SI
# because RocketPy is; conversion happens only at the edges.

# --- mean wind -----------------------------------------------------------------------------
# Upper cap: Tripoli Unified Safety Code 9-3, no launch when SUSTAINED surface winds exceed
# 20 mph (29.3 ft/s). Gusts ride on top of this and are not capped.
# PLACEHOLDER for FAR: confirm the FAR-OUT / FAR site wind limit and use it here.
H_REF_FT = 33.0                    # ft AGL, standard anemometer height (10 m); W_ref is defined here
W_MAX_FPS = 20 * 5280 / 3600       # ft/s, 20 mph (same as Sockeye/mc_wind_aoa.py)

# Used only when WIND_SOURCE = "envelope" (Sockeye's assumption, kept for comparison). The "era5"
# source draws speed, direction and shear together from far_climatology.py instead.
# Supported: ("uniform", lo, hi), ("weibull", k, c), ("list", [...]), all in ft/s, truncated at W_MAX_FPS.
WIND_SPEED_DIST = ("uniform", 0.0, W_MAX_FPS)
WIND_DIR_DIST = ("uniform", 0.0, 360.0)   # wind FROM direction, deg (0 = from north)

# ASSUMPTION: power-law profile, 1/7 = textbook neutral-stability value over open terrain.
# "era5": used ABOVE H_SHEAR_TOP_FT only; below it each run uses its own ERA5 10-100 m exponent.
# "envelope": used at all heights (same as Sockeye).
ALPHA = 1 / 7
H_SHEAR_TOP_FT = 100.0 / FT        # ft AGL (= 100 m, the top ERA5 level downloaded)
SHEAR_CLIP = (0.0, 0.6)            # ERA5 exponents clipped to this range (backing/jet hours give odd ratios)
H_FLOOR_FT = 3.0                   # ft AGL; mean profile held below this
H_TOP_FT = None                    # ft AGL; mean wind held above this. None = power law to apogee

# --- continuous turbulence (Dryden, MIL-HDBK-1797 low altitude) ------------------------------
TURB_H_MIN_FT = 10.0               # MIL low-altitude model is defined from 10 ft AGL
TURB_TOP_FT = None                 # ft AGL; no turbulence above this. None = all altitudes
TURB_SCALE = 1.0                   # multiplies sigma, for sensitivity studies (1.0 = MIL model)

# --- discrete 1-cosine gust ---------------------------------------------------------------
# Amplitude: 30 mph (44.0 ft/s), the FAR OUT requirement for LOAD-2 "Aerodynamic bending at max Q with
# [TBD] mph gust" (EX-STR-001); 30 mph per Luka 2026-11-22, the requirements sheet still says TBD.
# Applied as the PEAK of the 1-cosine gust, added on top of the steady wind + turbulence.
# (Was the NASA Apollo/Shuttle 9 m/s = 29.5 ft/s design gust; Leahy, NASA MSFC, 2008.)
GUST_AMPLITUDE = 30 * 5280 / 3600  # ft/s (= 30 mph = 13.4 m/s), fixed; or ("uniform", lo, hi) in ft/s
# Half-width is NOT set by the requirement: kept at the NASA 60-300 m wavelength (~100-500 ft half-width).
GUST_HALF_WIDTH_FT = ("uniform", 100.0, 500.0)   # ft

# --- analysis -------------------------------------------------------------------------------
# AoA near apogee is large but meaningless (V -> 0). "Ascent" AoA only counts q >= Q_FRAC * qmax.
# The same band (on the nominal flight) is where discrete-gust centres are placed.
Q_FRAC = 0.05
# Hoult's loads condition is burnout, and he takes the ENVELOPE of the AoA oscillation there rather
# than its instantaneous value. aoa_env_burnout = max AoA within +/- this many seconds of burnout.
# Check the pitch natural frequency printed in the report: the window should span >= 1 period.
BURNOUT_WINDOW_S = 0.5

# Solver step cap. Gusts add short-wavelength structure the adaptive step could stride over.
# Checked on four max-wind gust cases (turb, discrete at 240 ft and 2,350 ft, both): inf / 0.01 /
# 0.005 / 0.002 s all agree within 1% on every AoA and q*alpha metric. 0.01 s resolves the shortest
# 100 ft half-width gust (~0.05 s at Mach 2) for ~1.5 s per run.
MAX_TIME_STEP = 0.01

# INTERNAL altitude grid the wind is tabulated on (m AGL, SI for RocketPy). Fine near the ground,
# where the turbulence length scale is only ~75 ft.
H_GRID = np.unique(np.concatenate([np.arange(0, 300, 1.0), np.arange(300, 3000, 2.0),
                                   np.arange(3000, 20001, 10.0)]))

RESULTS = HERE / "results"
# ==========================================================================================


# ------------------------------------------------------------------ sampling helpers
def _draw(rng, dist, cap=None):
    if isinstance(dist, (int, float)):
        return float(dist)
    kind = dist[0]
    if kind == "uniform":
        return rng.uniform(dist[1], dist[2])
    if kind == "list":
        vals = [v for v in dist[1] if cap is None or v <= cap]
        return float(rng.choice(vals))
    if kind == "weibull":
        k, c = dist[1], dist[2]
        while True:  # truncate at cap by rejection
            w = c * rng.weibull(k)
            if cap is None or w <= cap:
                return w
    raise ValueError(f"unknown distribution {dist}")


def mean_shape(h, alpha_low=ALPHA):
    """Profile shape at h [m AGL], = 1 at H_REF_FT. Exponent alpha_low up to H_SHEAR_TOP_FT, ALPHA above.
    With alpha_low = ALPHA this is the single power law Sockeye uses."""
    h = np.maximum(np.asarray(h, float), H_FLOOR_FT * FT)
    if H_TOP_FT is not None:
        h = np.minimum(h, H_TOP_FT * FT)
    h_ref, h_b = H_REF_FT * FT, H_SHEAR_TOP_FT * FT
    low = (np.minimum(h, h_b) / h_ref) ** alpha_low
    return low * (np.maximum(h, h_b) / h_b) ** ALPHA


def dryden_sigma_L(h_m, w20):
    """MIL-HDBK-1797 low-altitude Dryden: sigma_u(=sigma_v) [m/s] and L_u(=L_v) [m] at h [m AGL]."""
    h = np.maximum(np.asarray(h_m, float) / FT, TURB_H_MIN_FT)       # ft
    hl = np.minimum(h, 1000.0)
    sigma = 0.1 * w20 / (0.177 + 0.000823 * hl) ** 0.4               # W20 in m/s -> sigma in m/s
    L_low = hl / (0.177 + 0.000823 * hl) ** 1.2                       # ft; = 1000 ft at 1000 ft
    L = np.where(h <= 1000, L_low, np.where(h >= 2000, 1750.0, 1000 + (h - 1000) * 0.75))
    return sigma, L * FT


def gauss_markov(noise, h, L):
    """Unit-variance first-order Gauss-Markov process along h with local correlation length L,
    driven by unit-normal `noise` (len(h)):  x[k] = rho x[k-1] + sqrt(1-rho^2) eps,  rho = exp(-dh/L)."""
    x = np.empty_like(h)
    x[0] = noise[0]
    rho = np.exp(-np.diff(h) / L[1:])
    for k in range(1, len(h)):
        x[k] = rho[k - 1] * x[k - 1] + math.sqrt(1 - rho[k - 1] ** 2) * noise[k]
    return x


_CLIM = None


def climatology():
    """ERA5 launch-window hours at FAR (cached after the first call), plus derived columns:
    alpha (10-100 m shear exponent) and launchable (sustained 10 m wind <= W_MAX_FPS)."""
    global _CLIM
    if _CLIM is None:
        c = clim.load()
        c["alpha"] = clim.shear_exponent(c, *SHEAR_CLIP)
        c["launchable"] = c["wind_10m_ms"] * FPS <= W_MAX_FPS
        _CLIM = c
    return _CLIM


def site_elevation():
    """FAR pad elevation, m ASL."""
    return clim.elevation(climatology())


class WindModel:
    """Draws one complete wind profile (mean + turbulence + discrete gust) per call."""

    def __init__(self, gusts, gust_band=(0.0, 3000.0), seed=None, source=WIND_SOURCE, calm=False):
        assert gusts in ("none", "turb", "discrete", "both")
        assert source in ("era5", "envelope")
        self.turb = gusts in ("turb", "both")
        self.discrete = gusts in ("discrete", "both")
        self.gust_band = gust_band
        self.source = source
        self.calm = calm            # zero mean wind (and so zero Dryden turbulence); gusts still apply
        if source == "era5":
            c = climatology()
            self.hours = np.flatnonzero(c["launchable"])
        self.rng = np.random.default_rng(seed)

    def reset_seed(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def realize(self):
        rng = self.rng
        if self.source == "era5":                                # one real launch-window hour
            c = climatology()
            i = int(rng.choice(self.hours))
            W, d_from, a_low = float(c["wind_10m_ms"][i]), float(c["dir_10m_deg"][i]), float(c["alpha"][i])
        else:
            W = _draw(rng, WIND_SPEED_DIST, W_MAX_FPS) * FT      # config is ft/s, profile is SI
            d_from, a_low, i = _draw(rng, WIND_DIR_DIST), ALPHA, -1
        if self.calm:
            W = 0.0                 # drawn anyway so the rest of the stream matches the windy runs
        turb = None
        if self.turb and W > 0:
            turb = (rng.standard_normal(len(H_GRID)), rng.standard_normal(len(H_GRID)))
        gust = None
        if self.discrete:
            A = _draw(rng, GUST_AMPLITUDE) * FT
            d = _draw(rng, GUST_HALF_WIDTH_FT) * FT
            gust = (A, d, rng.uniform(*self.gust_band), rng.uniform(0, 360))
        u, v, info = wind_profile(W, d_from, turb_noise=turb, gust=gust, alpha_low=a_low)
        info["era5_hour_index"] = i
        return u, v, info


def wind_profile(W, d_from, turb_noise=None, gust=None, h=H_GRID, alpha_low=ALPHA):
    """Deterministic wind profile on h [m AGL] -> (u_east, v_north, info), all SI (RocketPy-facing).

    W           mean wind at H_REF_FT [m/s];  d_from: direction it blows FROM [deg]
    turb_noise  None, or two unit-normal arrays (len(h)) driving the longitudinal and lateral
                Dryden components; same noise -> same turbulence realization
    gust        None, or (amplitude m/s, half-width m, centre m AGL, direction it blows TOWARD deg)
    alpha_low   shear exponent below H_SHEAR_TOP_FT (ALPHA above)
    """
    e = np.array([-math.sin(math.radians(d_from)), -math.cos(math.radians(d_from))])  # blows toward
    n = np.array([-e[1], e[0]])                                                       # lateral
    mean = W * mean_shape(h, alpha_low)
    u, v = mean * e[0], mean * e[1]
    info = dict(wind_ref_speed=W, wind_from_deg=d_from, wind_alpha=alpha_low,
                w20=W * float(mean_shape(20 * FT, alpha_low)), era5_hour_index=-1,
                gust_center_agl=np.nan, gust_half_width=np.nan, gust_amp=np.nan, gust_dir_deg=np.nan)

    if turb_noise is not None and W > 0:
        sig, L = dryden_sigma_L(h, info["w20"])
        sig = sig * TURB_SCALE
        if TURB_TOP_FT is not None:
            sig = np.where(h <= TURB_TOP_FT * FT, sig, 0.0)
        a_long = sig * gauss_markov(turb_noise[0], h, L)
        a_lat = sig * gauss_markov(turb_noise[1], h, L)
        u = u + a_long * e[0] + a_lat * n[0]
        v = v + a_long * e[1] + a_lat * n[1]

    if gust is not None:
        A, d, hc, gdir = gust
        x = h - (hc - d)
        g = np.where((x >= 0) & (x <= 2 * d), A / 2 * (1 - np.cos(np.pi * x / d)), 0.0)
        u = u + g * math.sin(math.radians(gdir))
        v = v + g * math.cos(math.radians(gdir))
        info.update(gust_center_agl=hc, gust_half_width=d, gust_amp=A, gust_dir_deg=gdir)
    return u, v, info


def apply_wind(env, u, v, info, h=H_GRID):
    """Install a tabulated wind profile (u, v on h m AGL) on a RocketPy Environment, in place."""
    h_asl = env.elevation + h
    kw = dict(inputs="Height Above Sea Level (m)", interpolation="linear", extrapolation="constant")
    env.wind_velocity_x = Function(np.column_stack([h_asl, u]), outputs="Wind Velocity X (m/s)", **kw)
    env.wind_velocity_y = Function(np.column_stack([h_asl, v]), outputs="Wind Velocity Y (m/s)", **kw)
    env.wind_speed = Function(np.column_stack([h_asl, np.hypot(u, v)]), outputs="Wind Speed (m/s)", **kw)
    env.gust_info = info                       # read back by the data collector
    return env


class GustyEnvironment(StochasticEnvironment):
    """StochasticEnvironment that also swaps in a fresh gusty wind profile on every create_object()."""

    def __init__(self, environment, wind_model: WindModel, **kwargs):
        self.wind_model = wind_model
        super().__init__(environment, **kwargs)

    def _set_stochastic(self, seed=None):
        super()._set_stochastic(seed)
        if hasattr(self, "wind_model"):
            self.wind_model.reset_seed(seed)   # parallel workers get distinct SeedSequences

    def create_object(self):
        env = super().create_object()
        u, v, info = self.wind_model.realize()
        apply_wind(env, u, v, info)
        self.last_rnd_dict.update(info)            # logged to inputs.txt
        return env


class FixedSurface(StochasticModel):
    """Passes a deterministic aero surface through StochasticRocket unchanged. RocketPy 1.13 has
    no StochasticFreeFormFins, and StochasticRocket rebuilds the Rocket from its stochastic parts."""

    def __init__(self, component):
        super().__init__(component)

    def create_object(self):
        self.last_rnd_dict = {"name": getattr(self.obj, "name", type(self.obj).__name__)}
        return self.obj


# ------------------------------------------------------------------ base environment / rocket
def pad_atmosphere():
    """Pad temperature [K] and pressure [Pa]: medians over the launchable ERA5 hours."""
    c = climatology()
    m = c["launchable"]
    return float(np.median(c["temp_2m_c"][m])) + 273.15, float(np.median(c["surface_pressure_hpa"][m])) * 100.0


def build_base_env():
    """FAR, June 1. Pad T and p from ERA5 (median launch-window hour), steelhead.py's constant lapse
    rate above. Wind is replaced every run by GustyEnvironment."""
    elev = site_elevation()
    (T0, P0), L = pad_atmosphere(), steelhead.LAPSE
    hs = range(int(elev) - 500, int(elev) + 20001, 100)
    T = [(h, T0 - L * (h - elev)) for h in hs]
    p = [(h, P0 * (t / T0) ** (9.80665 / (287.0531 * L))) for h, t in T]
    env = Environment(latitude=clim.LATITUDE, longitude=clim.LONGITUDE, elevation=elev,
                      date=(LAUNCH_YEAR, *clim.LAUNCH_DATE, 12), timezone=clim.TIMEZONE)
    env.set_atmospheric_model(type="custom_atmosphere", pressure=p, temperature=T, wind_u=0.0, wind_v=0.0)
    return env


def build_stochastic_rocket(misalign: MIS.Spec | None = None):
    """Steelhead rebuilt from stochastic parts, all pinned to nominal. With `misalign`, a
    MisalignedRocket that adds fresh build errors (and flies the fins as individual panels) each run."""
    r = steelhead.rocket
    # Drag passed as the raw (Mach, Cd) table in a one-item list (= always pick it). Left as None,
    # RocketPy re-encodes the rocket's internal drag Function into the inputs log every run (~7 MB, ~5 s).
    drag = dict(power_off_drag=[steelhead.CD], power_on_drag=[steelhead.CD])
    if misalign is None:
        sr = StochasticRocket(r, **drag)
    else:
        fin_set, fin_pos = MIS.find_fin_set(r)
        sr = MIS.MisalignedRocket(r, misalign, fin_set, fin_pos, **drag)

    # IMPORTANT: in RocketPy's stochastic API a bare number is read as a STANDARD DEVIATION about the
    # object's nominal value, not as the value itself. Pin every position as (nominal, 0).
    fixed = lambda x: (float(x), 0.0)
    sr.add_motor(steelhead.motor, position=fixed(r.motor_position))
    for surf, pos in r.aerodynamic_surfaces:
        # Wrap explicitly: RocketPy 1.13's add_nose/add_tail pass `component=` to wrappers whose
        # first argument is `nosecone` / `tail`, so handing them a bare NoseCone/Tail raises TypeError.
        if isinstance(surf, NoseCone):
            sr.add_nose(StochasticNoseCone(surf), position=fixed(pos.z))
        elif isinstance(surf, Tail):
            sr.add_tail(StochasticTail(surf), position=fixed(pos.z))
        elif isinstance(surf, FreeFormFins):
            if misalign is None:     # else MisalignedRocket adds the panels itself
                sr._add_surfaces(FixedSurface(surf), fixed(pos.z), FreeFormFins, FixedSurface,
                                 "free-form fins passthrough")
        else:
            raise TypeError(f"add a Stochastic wrapper for {type(surf).__name__}")
    for chute in r.parachutes:
        sr.add_parachute(StochasticParachute(chute))

    # guard: the rebuilt rocket must be Steelhead, not a perturbed copy (with misalignment: the
    # zero-error panel version must match the fin set; misalignment_check.py tests this in flight)
    test = sr.create_object() if misalign is None else sr.create_nominal()
    for name, a, b in [("static margin @ t=0", test.static_margin(0), r.static_margin(0)),
                       ("motor position", test.motor_position, r.motor_position),
                       ("CG @ t=0", test.center_of_mass(0), r.center_of_mass(0))]:
        if abs(a - b) > 1e-6 * max(1.0, abs(b)):
            raise RuntimeError(f"stochastic rocket differs from steelhead.rocket: {name} {a:.4f} vs {b:.4f}")
    return sr


# ------------------------------------------------------------------ metrics
def _series(flight):
    """AoA [deg], q [Pa], Mach, altitude AGL on the solver's time grid, rail exit -> apogee."""
    t = np.asarray(flight.angle_of_attack.x_array)
    aoa = np.asarray(flight.angle_of_attack.y_array)
    q = np.asarray(flight.dynamic_pressure.get_value(t))
    mach = np.asarray(flight.mach_number.get_value(t))
    z = np.asarray(flight.z.get_value(t)) - flight.env.elevation
    t_end = flight.apogee_time if flight.apogee_time > 0 else t[-1]
    m = (t >= flight.out_of_rail_time) & (t <= t_end)
    return t[m], aoa[m], q[m], mach[m], z[m]


def series_us(flight):
    """_series in US units: t [s], AoA [deg], q [psi], Mach, altitude AGL [ft]."""
    t, a, q, mach, z = _series(flight)
    return t, a, q / PSI, mach, z / FT


def _peaks(f):
    """All AoA metrics in one pass, in US units (data collectors read from this cache)."""
    if getattr(f, "_aoa_cache", None) is None:
        t, a, q, mach, z = _series(f)
        burn = t <= steelhead.motor.burn_out_time
        asc = q >= Q_FRAC * q.max()
        i_a = np.flatnonzero(asc)[np.argmax(a[asc])]
        i_qa = int(np.argmax(q * a))
        t_r = f.out_of_rail_time
        z_r = f.z(t_r)
        t_b = steelhead.motor.burn_out_time
        near_b = np.abs(t - t_b) <= BURNOUT_WINDOW_S
        f._aoa_cache = dict(
            aoa_burnout=float(f.angle_of_attack(t_b)),
            aoa_env_burnout=float(a[near_b].max()) if near_b.any() else float("nan"),
            aoa_rail_exit=float(f.angle_of_attack(t_r)),
            wind_rail_exit_fps=float(f.env.wind_speed(z_r)) * FPS,
            aoa_max_powered=float(a[burn].max()),
            aoa_max_ascent=float(a[i_a]),
            aoa_max_ascent_alt_ft=float(z[i_a]) / FT,
            aoa_max_ascent_mach=float(mach[i_a]),
            max_q_psi=float(q.max()) / PSI,
            aoa_at_max_q=float(a[int(np.argmax(q))]),
            max_q_alpha_psideg=float(q[i_qa] * a[i_qa]) / PSI,
            q_alpha_time=float(t[i_qa]),
            q_alpha_alt_ft=float(z[i_qa]) / FT,
            q_alpha_aoa=float(a[i_qa]),
            q_alpha_q_psi=float(q[i_qa]) / PSI,
            q_alpha_mach=float(mach[i_qa]),
            apogee_agl_ft=float(f.apogee - f.env.elevation) / FT,
        )
    return f._aoa_cache


_PEAK_KEYS = ["aoa_rail_exit", "wind_rail_exit_fps", "aoa_burnout", "aoa_env_burnout",
              "aoa_max_powered", "aoa_max_ascent",
              "aoa_max_ascent_alt_ft", "aoa_max_ascent_mach", "max_q_psi", "aoa_at_max_q",
              "max_q_alpha_psideg", "q_alpha_time", "q_alpha_alt_ft", "q_alpha_aoa", "q_alpha_q_psi",
              "q_alpha_mach", "apogee_agl_ft"]
_INFO_KEYS = {  # output column -> (gust_info key, scale)
    "wind_ref_fps": ("wind_ref_speed", FPS), "wind_from_deg": ("wind_from_deg", 1.0),
    "wind_alpha": ("wind_alpha", 1.0), "era5_hour_index": ("era5_hour_index", 1.0),
    "gust_center_agl_ft": ("gust_center_agl", FPS), "gust_half_width_ft": ("gust_half_width", FPS),
    "gust_amp_fps": ("gust_amp", FPS),
}

DATA_COLLECTOR = {k: (lambda f, src=src, sc=sc: float(f.env.gust_info[src]) * sc)
                  for k, (src, sc) in _INFO_KEYS.items()}
DATA_COLLECTOR.update({k: (lambda f, k=k: _peaks(f)[k]) for k in _PEAK_KEYS})
DATA_COLLECTOR["rail_exit_fps"] = lambda f: float(f.out_of_rail_velocity) * FPS


def _roll(f):
    if getattr(f, "_roll_cache", None) is None:
        f._roll_cache = MIS.roll_metrics(f, steelhead.rocket, steelhead.motor.burn_out_time)
    return f._roll_cache


DATA_COLLECTOR.update({k: (lambda f, k=k: _roll(f)[k]) for k in MIS.ROLL_KEYS})
_N_FINS = MIS.find_fin_set(steelhead.rocket)[0].n
MISALIGN_COLLECTOR = {k: (lambda f, k=k: f.rocket.misalign_info[k]) for k in MIS.record_keys(_N_FINS)}


def data_collector(misalign=MISALIGN):
    return {**DATA_COLLECTOR, **(MISALIGN_COLLECTOR if misalign else {})}


EXPORT = ["apogee_time", "out_of_rail_time", "max_mach_number"]   # apogee is collected in ft above


# ------------------------------------------------------------------ run / load / report / plot
def nominal_flight():
    """No-wind flight (base for StochasticFlight) and the altitude band where q >= Q_FRAC * qmax."""
    nominal = Flight(rocket=steelhead.rocket, environment=build_base_env(), rail_length=steelhead.RAIL_LENGTH,
                     inclination=steelhead.INCLINATION, heading=steelhead.HEADING,
                     terminate_on_apogee=True, max_time=600, max_time_step=MAX_TIME_STEP)
    tn = np.asarray(nominal.dynamic_pressure.x_array)
    qn = np.asarray(nominal.dynamic_pressure.y_array)
    band_top = float(nominal.z(tn[qn >= Q_FRAC * qn.max()].max()) - nominal.env.elevation)
    return nominal, (0.0, band_top)


def out_dir_for(gusts, source=WIND_SOURCE, misalign=MISALIGN, calm=CALM):
    """results/mc_wind_aoa_<gusts>[_envelope][_calm][_misalign]; plain name = ERA5 wind-only run."""
    return RESULTS / (f"mc_wind_aoa_{gusts}" + ("" if source == "era5" else f"_{source}")
                      + ("_calm" if calm else "") + ("_misalign" if misalign else ""))


def run_monte_carlo(n=N_SIMS, seed=SEED, gusts=GUSTS, parallel=PARALLEL, source=WIND_SOURCE,
                    misalign=MISALIGN, calm=CALM):
    """Run the Monte Carlo, write summary.csv. Returns (results dict, nominal flight, gust band)."""
    out_dir = out_dir_for(gusts, source, misalign, calm)
    out_dir.mkdir(parents=True, exist_ok=True)
    nominal, band = nominal_flight()

    wind = WindModel(gusts, gust_band=band, source=source, calm=calm)
    s_env = GustyEnvironment(build_base_env(), wind)
    wind.reset_seed(seed)   # StochasticEnvironment re-seeds with None on init
    s_rocket = build_stochastic_rocket(MISALIGN_SPEC if misalign else None)
    if misalign:
        s_rocket.reset_seed(seed)   # own stream: same seed -> same winds as the wind-only run
    s_flight = StochasticFlight(nominal, terminate_on_apogee=True)
    collector = data_collector(misalign)

    mc = MonteCarlo(filename=str(out_dir / "steelhead_wind"), environment=s_env, rocket=s_rocket,
                    flight=s_flight, export_list=EXPORT, data_collector=collector)
    mc.simulate(number_of_simulations=n, append=False, parallel=parallel)

    res = {k: np.asarray(v, dtype=float) for k, v in mc.results.items()}
    keys = list(collector) + [k for k in EXPORT if k in res]
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        w.writerows(zip(*(res[k] for k in keys)))
    return res, nominal, band


def load_results(gusts=GUSTS, source=WIND_SOURCE, misalign=MISALIGN, calm=CALM):
    """Read a previous run's summary.csv back into the same dict run_monte_carlo returns."""
    with open(out_dir_for(gusts, source, misalign, calm) / "summary.csv") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def print_report(res, nominal, band, gusts, source=WIND_SOURCE, calm=CALM):
    n_ok = len(res["wind_ref_fps"])
    discrete = gusts in ("discrete", "both")
    src = ("ERA5 FAR June launch-window hours, 10-100 m shear per hour" if source == "era5"
           else f"{WIND_SPEED_DIST[0]} envelope, alpha={ALPHA:.3f}")
    if calm:
        src = "CALM (zero)"
    print(f"{n_ok} runs  |  gusts: {gusts}  |  mean wind: {src}, cap "
          f"{W_MAX_FPS:.1f} ft/s @ {H_REF_FT:g} ft AGL  |  build errors: "
          f"{'ON' if MIS.has_misalignment(res) else 'off'}")
    if discrete:
        amp = GUST_AMPLITUDE if isinstance(GUST_AMPLITUDE, tuple) else f"{GUST_AMPLITUDE:.1f}"
        print(f"discrete gust: amplitude {amp} ft/s, half-width {GUST_HALF_WIDTH_FT} ft, centre uniform over "
              f"{band[0] / FT:,.0f}-{band[1] / FT:,.0f} ft AGL (q >= {Q_FRAC:.0%} qmax on nominal)")
    print(f"nominal (no wind): rail exit {nominal.out_of_rail_velocity * FPS:.1f} ft/s, max q "
          f"{nominal.max_dynamic_pressure / PSI:.1f} psi, apogee {(nominal.apogee - nominal.env.elevation) / FT:,.0f} ft AGL\n")

    rows = [("AoA at rail exit [deg]", "aoa_rail_exit"),
            (f"AoA envelope, burnout +/-{BURNOUT_WINDOW_S:g} s [deg]", "aoa_env_burnout"),
            ("max AoA, powered [deg]", "aoa_max_powered"),
            (f"max AoA, ascent q>={Q_FRAC:.0%} qmax [deg]", "aoa_max_ascent"),
            ("AoA at max q [deg]", "aoa_at_max_q"),
            ("max q*alpha [psi*deg]", "max_q_alpha_psideg")]
    print(f"{'':38s}{'P50':>8s}{'P95':>8s}{'P99':>8s}{'max':>8s}")
    for label, k in rows:
        p50, p95, p99 = np.percentile(res[k], [50, 95, 99])
        print(f"{label:38s}{p50:8.2f}{p95:8.2f}{p99:8.2f}{res[k].max():8.2f}")

    i = int(np.argmax(res["max_q_alpha_psideg"]))
    print(f"\nworst q*alpha run: {res['max_q_alpha_psideg'][i]:.1f} psi*deg at t={res['q_alpha_time'][i]:.2f} s, "
          f"{res['q_alpha_alt_ft'][i]:,.0f} ft AGL, M{res['q_alpha_mach'][i]:.2f}, q={res['q_alpha_q_psi'][i]:.1f} psi, "
          f"AoA={res['q_alpha_aoa'][i]:.2f} deg | mean wind {res['wind_ref_fps'][i]:.1f} ft/s"
          + (f", gust centre {res['gust_center_agl_ft'][i]:,.0f} ft, half-width {res['gust_half_width_ft'][i]:.0f} ft"
             if discrete else ""))
    k = int(np.argmax(res["wind_rail_exit_fps"]))
    w_r, v_r = res["wind_rail_exit_fps"][k], res["rail_exit_fps"][k]
    print(f"hand check (largest wind at rail exit): atan({w_r:.1f}/{v_r:.1f}) = "
          f"{math.degrees(math.atan2(w_r, v_r)):.1f} deg  vs RocketPy {res['aoa_rail_exit'][k]:.1f} deg")
    if MIS.has_misalignment(res):
        MIS.print_report(res, MISALIGN_SPEC, MIS.lever_arm_m(steelhead.rocket, MISALIGN_SPEC)[1],
                         still_air=calm and gusts == "none")


def make_plots(res, nominal, gusts, save=True, source=WIND_SOURCE, calm=CALM):
    """Result plots; saved into the run's results folder. Returns {name: figure}.
      distributions          histograms of AoA at rail exit, max AoA once up to speed and max q*alpha (P95/P99)
      rail_exit_aoa          AoA at rail exit vs the wind the rocket actually felt there
      qalpha_vs_gust_alt     max AoA once up to speed and max q*alpha vs where the discrete gust was (if gusts on)
      misalignment           AoA vs thrust-line offset, roll rate vs fin cant, roll/pitch ratio (if build errors on)
    "Max AoA once up to speed" = largest AoA while q >= Q_FRAC * max q: leaves out the slow first second
    off the rail and the end of the climb, where the rocket is nearly stopped."""
    misalign = MIS.has_misalignment(res)
    out_dir = out_dir_for(gusts, source, misalign, calm)
    figs = {}

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for a_, x, lab in [(ax[0], res["aoa_rail_exit"], "AoA at rail exit [deg]"),
                       (ax[1], res["aoa_max_ascent"], "max AoA once up to speed [deg]"),
                       (ax[2], res["max_q_alpha_psideg"], "max q·α [psi·deg]")]:
        a_.hist(x, bins=30, color="C0")
        for pct, ls in [(95, "--"), (99, ":")]:
            a_.axvline(np.percentile(x, pct), color="k", ls=ls, lw=1, label=f"P{pct}")
        a_.set(xlabel=lab, ylabel="number of runs")
        a_.legend()
    fig.tight_layout()
    figs["distributions"] = fig

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(res["wind_rail_exit_fps"], res["aoa_rail_exit"], s=6, alpha=.5, label="runs")
    w = np.linspace(0, res["wind_rail_exit_fps"].max(), 50)
    ax.plot(w, np.degrees(np.arctan2(w, np.median(res["rail_exit_fps"]))), "k--", lw=1,
            label="hand calc: atan(wind / rail-exit speed)")
    ax.set(xlabel="wind at rail-exit height [ft/s]", ylabel="AoA at rail exit [deg]")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    figs["rail_exit_aoa"] = fig

    if gusts in ("discrete", "both"):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        h_maxq = float(nominal.z(nominal.max_dynamic_pressure_time) - nominal.env.elevation) / FT
        for a_, k, lab in [(ax[0], "aoa_max_ascent", "max AoA once up to speed [deg]"),
                           (ax[1], "max_q_alpha_psideg", "max q·α [psi·deg]")]:
            sc = a_.scatter(res["gust_center_agl_ft"], res[k], s=6, c=res["gust_half_width_ft"], cmap="viridis")
            a_.axvline(h_maxq, color="k", ls=":", lw=1, label="max q (no-wind flight)")
            a_.set(xlabel="gust centre altitude [ft above ground]", ylabel=lab)
            a_.grid(alpha=.3)
        ax[0].legend()
        fig.colorbar(sc, ax=ax, label="gust half-width [ft]")
        figs["qalpha_vs_gust_alt"] = fig

    if misalign:
        figs["misalignment"] = MIS.plot(res, f"Steelhead build errors: {MISALIGN_SPEC.describe()}")

    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, f in figs.items():
            f.savefig(out_dir / f"{name}.png", dpi=150)
    return figs


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--n", type=int, default=N_SIMS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--gusts", choices=["none", "turb", "discrete", "both"], default=GUSTS)
    ap.add_argument("--wind-source", choices=["era5", "envelope"], default=WIND_SOURCE)
    ap.add_argument("--no-misalign", dest="misalign", action="store_false", default=MISALIGN,
                    help="wind only, no build errors (the pre-2026-11-29 runs)")
    ap.add_argument("--calm", action="store_true", default=CALM,
                    help="zero mean wind; with --gusts none the AoA comes from build errors alone")
    ap.add_argument("--parallel", action="store_true", default=PARALLEL,
                    help="needs `pip install multiprocess`; RocketPy then seeds each worker itself, "
                         "so parallel runs are NOT reproducible from --seed")
    args = ap.parse_args()
    res, nominal, band = run_monte_carlo(args.n, args.seed, args.gusts, args.parallel, args.wind_source,
                                         args.misalign, args.calm)
    print(f"\nresults -> {out_dir_for(args.gusts, args.wind_source, args.misalign, args.calm)}")
    print_report(res, nominal, band, args.gusts, args.wind_source, args.calm)
    make_plots(res, nominal, args.gusts, source=args.wind_source, calm=args.calm)


if __name__ == "__main__":
    main()

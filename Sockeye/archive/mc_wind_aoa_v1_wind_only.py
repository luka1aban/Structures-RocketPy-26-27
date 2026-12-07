"""
Sockeye - Monte Carlo over wind conditions to estimate the maximum angle of attack (AoA).

What varies: only the WIND (StochasticEnvironment). Rocket, motor and launch rail are the
deterministic OpenRocket-matched model from sockeye.py, so the AoA spread comes from weather alone.

Wind model (see CONFIG):
    u(h), v(h) = W_ref * [sin, cos](direction toward) * shape(h)
    shape(h)   = (max(h_agl, H_FLOOR) / H_REF) ** ALPHA      power-law profile, = 1 at H_REF
  - The base Environment carries the unit profile shape(h) on both u and v.
  - StochasticEnvironment's wind_velocity_x_factor / _y_factor multiply that profile
    (RocketPy 1.13: factor * base Function). A shared CustomSampler draws (speed, direction) once
    per run and returns the east / north components, so speed and direction stay physically paired.

Outputs (results/mc_wind_aoa/):
    sockeye_wind.inputs.txt / .outputs.txt / .errors.txt   RocketPy MonteCarlo logs
    summary.csv                                             one row per run, all AoA metrics
    aoa_vs_wind.png, aoa_histograms.png                     plots
Printed: percentile table, AoA vs wind-speed envelope, and a rail-exit hand check.

Usage (from RocketPy/):
    .venv/bin/python Sockeye/mc_wind_aoa.py                 # N_SIMS from CONFIG
    .venv/bin/python Sockeye/mc_wind_aoa.py --n 1000 --parallel

LIMITS - read before using a number from this for design:
  * Steady wind profile only. No gusts or turbulence, so it does NOT capture gust-induced AoA at
    rail exit, which is often the real driver. Treat results as steady-wind AoA.
  * The speed and direction distributions below are PLACEHOLDERS (an envelope over the launch-
    allowed range), not site climatology. Percentiles depend on them; the AoA-vs-wind envelope
    (aoa_vs_wind.png) does not, so read worst-case values off that.
  * AoA here feeds loads as a first-order input. Flight-critical structure still needs its own
    load cases, margins and review sign-off.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rocketpy import Environment, Flight, MonteCarlo
from rocketpy.rocket.aero_surface import FreeFormFins, NoseCone, Tail
from rocketpy.stochastic import (
    CustomSampler,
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
import sockeye  # noqa: E402  (deterministic env/motor/rocket matched to OpenRocket)

# =============================================================================== CONFIG
N_SIMS = 500
SEED = 2027
PARALLEL = False

# --- wind speed at the reference height ------------------------------------------------
# Upper cap: Tripoli Unified Safety Code 9-3, no launch when SUSTAINED surface winds
# exceed 20 mph (8.94 m/s). IREC builds on the Tripoli code. Gusts above this are not excluded.
H_REF = 10.0                       # m AGL, standard anemometer height; W_ref is defined here
W_MAX = 20 * 0.44704               # m/s, 20 mph

# PLACEHOLDER distribution: uniform over the launch-allowed range (an envelope, not climatology).
# Replace with a fit to site data, e.g. ("weibull", k, c) from June surface obs near the
# launch site. Supported: ("uniform", lo, hi), ("weibull", k, c), ("list", [speeds...]).
# Weibull and list draws are truncated at W_MAX.
WIND_SPEED_DIST = ("uniform", 0.0, W_MAX)

# PLACEHOLDER: wind FROM direction, deg (meteorological, 0 = from north). Uniform = no prior.
# Replace with a wind rose if one is available. Supported: ("uniform", lo, hi), ("list", [...]).
WIND_DIR_DIST = ("uniform", 0.0, 360.0)

# --- vertical profile --------------------------------------------------------------------
# ASSUMPTION: power law, ALPHA = 1/7 is the textbook neutral-stability value over open terrain.
# Daytime convective conditions tend to give less shear, stable/night conditions more.
# Run again with other ALPHA values to bracket it. ALPHA = 0 gives a constant-with-altitude wind.
ALPHA = 1 / 7
H_FLOOR = 1.0                      # m AGL; below this the profile is held (power law -> 0 at ground)
H_TOP = None                       # m AGL; above this the wind is held constant. None = power law to apogee

# --- analysis windows ----------------------------------------------------------------------
# AoA near apogee is large but meaningless (V -> 0, q -> 0). "Ascent" AoA only counts points
# with dynamic pressure >= Q_FRAC * that flight's max q.
Q_FRAC = 0.05

# Solver step cap. Checked on a max-wind crosswind case: 0.01 s and 0.002 s change every AoA
# metric by < 1% vs the default adaptive step, at 2-9x the run time.
MAX_TIME_STEP = float("inf")

OUT_DIR = HERE / "results" / "mc_wind_aoa"
# ==========================================================================================


# ------------------------------------------------------------------ wind samplers
def _draw(rng, dist, cap=None):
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


class WindDraw:
    """Draws one (speed, from-direction) pair per Monte Carlo run and hands out its components."""

    def __init__(self, speed_dist, dir_dist, cap, seed=None):
        self.speed_dist, self.dir_dist, self.cap = speed_dist, dir_dist, cap
        self.rng = np.random.default_rng(seed)
        self.u = self.v = 0.0

    def new(self):
        w = _draw(self.rng, self.speed_dist, self.cap)
        d_from = math.radians(_draw(self.rng, self.dir_dist))
        # wind blows TOWARD d_from + 180 deg; x = east, y = north
        self.u, self.v = -w * math.sin(d_from), -w * math.cos(d_from)

    def reset_seed(self, seed=None):
        self.rng = np.random.default_rng(seed)


class WindComponent(CustomSampler):
    """CustomSampler for one wind factor. The x sampler triggers the new draw; y reuses it.
    Relies on StochasticEnvironment storing wind_velocity_x_factor before _y_factor
    (true in RocketPy 1.13: attributes are sampled in __init__ order)."""

    def __init__(self, draw: WindDraw, axis: str):
        self.draw, self.axis = draw, axis

    def sample(self, n_samples=1):
        out = []
        for _ in range(n_samples):
            if self.axis == "x":
                self.draw.new()
                out.append(self.draw.u)
            else:
                out.append(self.draw.v)
        return out

    def reset_seed(self, seed=None):
        if self.axis == "x":
            self.draw.reset_seed(seed)


class FixedSurface(StochasticModel):
    """Passes a deterministic aero surface through StochasticRocket unchanged. RocketPy 1.13 has
    no StochasticFreeFormFins, and StochasticRocket rebuilds the Rocket from its stochastic parts."""

    def __init__(self, component):
        super().__init__(component)

    def create_object(self):
        self.last_rnd_dict = {"name": getattr(self.obj, "name", type(self.obj).__name__)}
        return self.obj


# ------------------------------------------------------------------ base environment
def build_base_env():
    """Same site and atmosphere as sockeye.env, with the UNIT wind profile on both axes."""
    elev = sockeye.ELEVATION
    agl = np.unique(np.concatenate([
        [0.0, 0.5, H_FLOOR, 2, 3, 5, 7.5, H_REF, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750],
        np.arange(1000, 20001, 500.0),
    ]))

    def shape(h):
        h = max(h, H_FLOOR)
        if H_TOP is not None:
            h = min(h, H_TOP)
        return (h / H_REF) ** ALPHA

    h_asl = elev + agl
    wind = [(float(h), shape(a)) for h, a in zip(h_asl, agl)]
    wind = [(elev - 500.0, shape(0.0))] + wind  # table must cover below the pad too

    T0, P0, L = sockeye.T0, sockeye.P0, sockeye.LAPSE
    hs = range(int(elev) - 500, int(elev) + 20001, 100)
    T = [(h, T0 - L * (h - elev)) for h in hs]
    p = [(h, P0 * (t / T0) ** (9.80665 / (287.0531 * L))) for h, t in T]

    env = Environment(latitude=sockeye.env.latitude, longitude=sockeye.env.longitude, elevation=elev)
    env.set_atmospheric_model(type="custom_atmosphere", pressure=p, temperature=T,
                              wind_u=wind, wind_v=wind)
    return env


# ------------------------------------------------------------------ stochastic rocket (fixed)
def build_stochastic_rocket():
    r = sockeye.rocket
    # Drag is passed as the raw (Mach, Cd) table in a one-item list (= always pick it). Left as None,
    # RocketPy re-encodes the rocket's internal drag Function into the inputs log every run (~7 MB, ~5 s).
    sr = StochasticRocket(r, power_off_drag=[sockeye.CD], power_on_drag=[sockeye.CD])

    # IMPORTANT: in RocketPy's stochastic API a bare number is read as a STANDARD DEVIATION about the
    # object's nominal value, not as the value itself. Pin every position as (nominal, 0).
    fixed = lambda x: (float(x), 0.0)
    sr.add_motor(sockeye.motor, position=fixed(r.motor_position))
    for surf, pos in r.aerodynamic_surfaces:
        # Wrap explicitly: RocketPy 1.13's add_nose/add_tail pass `component=` to wrappers whose
        # first argument is `nosecone` / `tail`, so handing them a bare NoseCone/Tail raises TypeError.
        if isinstance(surf, NoseCone):
            sr.add_nose(StochasticNoseCone(surf), position=fixed(pos.z))
        elif isinstance(surf, Tail):
            sr.add_tail(StochasticTail(surf), position=fixed(pos.z))
        elif isinstance(surf, FreeFormFins):
            sr._add_surfaces(FixedSurface(surf), fixed(pos.z), FreeFormFins, FixedSurface,
                             "free-form fins passthrough")
        else:
            raise TypeError(f"add a Stochastic wrapper for {type(surf).__name__}")
    for chute in r.parachutes:
        sr.add_parachute(StochasticParachute(chute))

    # guard: the rebuilt rocket must be Sockeye, not a perturbed copy
    test = sr.create_object()
    for name, a, b in [("static margin @ t=0", test.static_margin(0), r.static_margin(0)),
                       ("motor position", test.motor_position, r.motor_position),
                       ("CG @ t=0", test.center_of_mass(0), r.center_of_mass(0))]:
        if abs(a - b) > 1e-6 * max(1.0, abs(b)):
            raise RuntimeError(f"stochastic rocket differs from sockeye.rocket: {name} {a:.4f} vs {b:.4f}")
    return sr


# ------------------------------------------------------------------ metrics
def _series(flight):
    """AoA [deg], q [Pa], Mach on the solver's time grid, from rail exit to apogee."""
    t = np.asarray(flight.angle_of_attack.x_array)
    aoa = np.asarray(flight.angle_of_attack.y_array)
    q = flight.dynamic_pressure.get_value(t)
    mach = flight.mach_number.get_value(t)
    t_end = flight.apogee_time if flight.apogee_time > 0 else t[-1]
    m = (t >= flight.out_of_rail_time) & (t <= t_end)
    return t[m], aoa[m], np.asarray(q)[m], np.asarray(mach)[m]


def wind_ref(flight):
    e = flight.env
    h = e.elevation + H_REF
    return float(e.wind_velocity_x(h)), float(e.wind_velocity_y(h))


def m_wind_speed(f):
    u, v = wind_ref(f)
    return math.hypot(u, v)


def m_wind_from(f):
    u, v = wind_ref(f)
    return math.degrees(math.atan2(-u, -v)) % 360


def m_aoa_rail_exit(f):
    return float(f.angle_of_attack(f.out_of_rail_time))


def m_aoa_max_powered(f):
    t, a, *_ = _series(f)
    burn = t <= sockeye.motor.burn_out_time
    return float(a[burn].max())


def m_aoa_max_ascent(f):
    t, a, q, _ = _series(f)
    return float(a[q >= Q_FRAC * q.max()].max())


def m_aoa_at_max_q(f):
    t, a, q, _ = _series(f)
    return float(a[np.argmax(q)])


def _qa(f):
    t, a, q, mach = _series(f)
    i = int(np.argmax(q * a))
    return t[i], a[i], q[i], mach[i]


DATA_COLLECTOR = {
    "wind_ref_speed": m_wind_speed,                   # m/s at H_REF AGL
    "wind_from_deg": m_wind_from,
    "rail_exit_speed": lambda f: float(f.out_of_rail_velocity),
    "aoa_rail_exit": m_aoa_rail_exit,                 # deg
    "aoa_max_powered": m_aoa_max_powered,             # deg, rail exit -> burnout
    "aoa_max_ascent": m_aoa_max_ascent,               # deg, rail exit -> apogee, q >= Q_FRAC*qmax
    "max_q": lambda f: float(f.max_dynamic_pressure),  # Pa
    "aoa_at_max_q": m_aoa_at_max_q,                   # deg
    "max_q_alpha": lambda f: float(_qa(f)[2] * _qa(f)[1]),  # Pa*deg, normal-load proxy
    "q_alpha_time": lambda f: float(_qa(f)[0]),
    "q_alpha_aoa": lambda f: float(_qa(f)[1]),
    "q_alpha_q": lambda f: float(_qa(f)[2]),
    "q_alpha_mach": lambda f: float(_qa(f)[3]),
}
EXPORT = ["apogee", "apogee_time", "out_of_rail_time", "out_of_rail_velocity", "max_mach_number"]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--n", type=int, default=N_SIMS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--parallel", action="store_true", default=PARALLEL,
                    help="needs `pip install multiprocess`; RocketPy then seeds each worker itself, "
                         "so parallel runs are NOT reproducible from --seed")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base_env = build_base_env()
    draw = WindDraw(WIND_SPEED_DIST, WIND_DIR_DIST, W_MAX, seed=args.seed)
    s_env = StochasticEnvironment(
        base_env,
        wind_velocity_x_factor=WindComponent(draw, "x"),
        wind_velocity_y_factor=WindComponent(draw, "y"),
    )
    draw.reset_seed(args.seed)  # StochasticEnvironment re-seeds custom samplers with None on init
    s_rocket = build_stochastic_rocket()

    # nominal (no-wind) flight: base for StochasticFlight and a reference row
    nominal = Flight(rocket=sockeye.rocket, environment=sockeye.env, rail_length=sockeye.RAIL_LENGTH,
                     inclination=sockeye.INCLINATION, heading=sockeye.HEADING,
                     terminate_on_apogee=True, max_time=600, max_time_step=MAX_TIME_STEP)
    s_flight = StochasticFlight(nominal, terminate_on_apogee=True)

    mc = MonteCarlo(filename=str(OUT_DIR / "sockeye_wind"), environment=s_env, rocket=s_rocket,
                    flight=s_flight, export_list=EXPORT, data_collector=DATA_COLLECTOR)
    mc.simulate(number_of_simulations=args.n, append=False, parallel=args.parallel)

    res = {k: np.asarray(v, dtype=float) for k, v in mc.results.items()}
    n_ok = len(res["wind_ref_speed"])
    keys = list(DATA_COLLECTOR) + [k for k in EXPORT if k in res]
    with open(OUT_DIR / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        w.writerows(zip(*(res[k] for k in keys)))

    # --------------------------------------------------------------- report
    print(f"\n{n_ok}/{args.n} runs OK  |  wind: {WIND_SPEED_DIST[0]} speed, cap {W_MAX:.2f} m/s @ "
          f"{H_REF:g} m AGL, power law alpha={ALPHA:.3f}  |  results -> {OUT_DIR}")
    print(f"nominal (no wind): rail exit {nominal.out_of_rail_velocity:.1f} m/s, "
          f"max q {nominal.max_dynamic_pressure / 1e3:.1f} kPa, apogee AGL {nominal.apogee - sockeye.ELEVATION:.0f} m\n")

    rows = [("AoA at rail exit [deg]", "aoa_rail_exit"),
            ("max AoA, powered [deg]", "aoa_max_powered"),
            (f"max AoA, ascent q>={Q_FRAC:.0%} qmax [deg]", "aoa_max_ascent"),
            ("AoA at max q [deg]", "aoa_at_max_q"),
            ("max q*alpha [kPa*deg]", "max_q_alpha")]
    print(f"{'':38s}{'P50':>8s}{'P95':>8s}{'P99':>8s}{'max':>8s}")
    for label, k in rows:
        x = res[k] / (1e3 if k == "max_q_alpha" else 1)
        p50, p95, p99 = np.percentile(x, [50, 95, 99])
        print(f"{label:38s}{p50:8.2f}{p95:8.2f}{p99:8.2f}{x.max():8.2f}")
    i = int(np.argmax(res["max_q_alpha"]))
    print(f"\nworst q*alpha run: {res['max_q_alpha'][i] / 1e3:.1f} kPa*deg at t={res['q_alpha_time'][i]:.2f} s, "
          f"M{res['q_alpha_mach'][i]:.2f}, q={res['q_alpha_q'][i] / 1e3:.1f} kPa, AoA={res['q_alpha_aoa'][i]:.2f} deg, "
          f"wind {res['wind_ref_speed'][i]:.1f} m/s from {res['wind_from_deg'][i]:.0f} deg")

    # envelope vs wind speed: independent of the (placeholder) speed distribution
    edges = np.arange(0, math.ceil(W_MAX) + 1, 1.0)
    print(f"\nmax AoA by wind-speed bin (envelope; does not depend on the speed distribution)")
    print(f"{'W_ref [m/s]':>12s}{'n':>5s}{'rail exit':>11s}{'powered':>9s}{'at max q':>10s}{'q*a kPa*deg':>13s}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (res["wind_ref_speed"] >= lo) & (res["wind_ref_speed"] < hi)
        if m.any():
            print(f"{lo:5.0f}-{hi:<6.0f}{m.sum():5d}{res['aoa_rail_exit'][m].max():11.2f}"
                  f"{res['aoa_max_powered'][m].max():9.2f}{res['aoa_at_max_q'][m].max():10.2f}"
                  f"{res['max_q_alpha'][m].max() / 1e3:13.1f}")

    # rail-exit hand check: alpha ~ atan(W_cg / V_rail), wind evaluated at the CG height at rail exit
    j = int(np.argmax(res["wind_ref_speed"]))
    v_rail = res["rail_exit_speed"][j]
    h_cg = max(nominal.z(nominal.out_of_rail_time) - sockeye.ELEVATION, H_FLOOR)
    w_cg = res["wind_ref_speed"][j] * (h_cg / H_REF) ** ALPHA
    print(f"\nhand check (strongest-wind run): atan(W_cg/V_rail) = atan({w_cg:.2f}/{v_rail:.1f}) = "
          f"{math.degrees(math.atan2(w_cg, v_rail)):.1f} deg  vs RocketPy {res['aoa_rail_exit'][j]:.1f} deg "
          f"(CG {h_cg:.1f} m AGL at rail exit; ignores the 4 deg rail tilt)")

    # --------------------------------------------------------------- plots
    ws = res["wind_ref_speed"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a_, k, lab in [(ax[0], "aoa_rail_exit", "AoA at rail exit"),
                       (ax[0], "aoa_max_powered", "max AoA, powered"),
                       (ax[1], "aoa_at_max_q", "AoA at max q")]:
        a_.scatter(ws, res[k], s=6, alpha=.5, label=lab)
    ax[0].set(xlabel=f"wind at {H_REF:g} m AGL [m/s]", ylabel="AoA [deg]", title="Low-speed AoA"); ax[0].legend()
    ax[1].set(xlabel=f"wind at {H_REF:g} m AGL [m/s]", ylabel="AoA [deg]", title="AoA at max q")
    sc = ax[2].scatter(ws, res["max_q_alpha"] / 1e3, s=6, c=res["q_alpha_mach"], cmap="viridis")
    fig.colorbar(sc, ax=ax[2], label="Mach at max q·α")
    ax[2].set(xlabel=f"wind at {H_REF:g} m AGL [m/s]", ylabel="max q·α [kPa·deg]", title="Normal-load proxy")
    for a_ in ax:
        a_.axvline(W_MAX, color="k", ls=":", lw=1)
        a_.grid(alpha=.3)
    fig.suptitle(f"Sockeye wind Monte Carlo, n={n_ok}, power law α={ALPHA:.3f} (steady wind, no gusts)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "aoa_vs_wind.png", dpi=150)

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    for a_, k, lab in zip(ax, ["aoa_rail_exit", "aoa_max_powered", "aoa_at_max_q", "max_q_alpha"],
                          ["AoA rail exit [deg]", "max AoA powered [deg]", "AoA at max q [deg]", "max q·α [kPa·deg]"]):
        x = res[k] / (1e3 if k == "max_q_alpha" else 1)
        a_.hist(x, bins=30)
        for p, ls in [(95, "--"), (99, ":")]:
            a_.axvline(np.percentile(x, p), color="k", ls=ls, lw=1, label=f"P{p}")
        a_.set(xlabel=lab)
    ax[0].legend()
    fig.suptitle("Distributions depend on the PLACEHOLDER wind-speed distribution")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "aoa_histograms.png", dpi=150)


if __name__ == "__main__":
    main()

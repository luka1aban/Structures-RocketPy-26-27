"""
Sockeye - discrete-gust sweep: one 1-cosine gust, placed at different points in the flight, at
different strengths and lengths. No steady wind, no turbulence, so every AoA in the results is
the response to that single gust.

Grid:
    gust centre   at the altitude the nominal (no-wind) Sockeye reaches at each time in GUST_TIMES
    half-width d  GUST_HALF_WIDTHS_FT (ft), the gust is 2d long
    strength      "moderate" / "severe": NASA/TM-2016-218229 Tables 53 / 51, discrete longitudinal
                  gust magnitude at the 1% risk level of exceedance, vs altitude and half-width
                  (the NASA tables are metric; they are converted on lookup)
                  "classical": the NASA Apollo/Shuttle 9 m/s design gust, for reference
                  "max": fixed MAX_GUST_FPS (75 ft/s), the team's chosen upper bound. Far beyond the
                  NASA severe 1% values, and big enough that rail-exit AoA leaves the range where
                  RocketPy's linear aerodynamics can be trusted

Gust shape (NASA MSFC, Leahy 2008):  V(x) = Vm/2 * (1 - cos(pi x / d)),  0 <= x <= 2d
Direction: perpendicular to the launch plane (Sockeye launches east, so the gust blows toward
north). NASA applies the discrete gust perpendicular to the vehicle axis.

Outputs (results/gust_sweep/):
    gust_sweep.csv              one row per (time, half-width, strength) run
    gust_profiles.png           every gust in the sweep: gust speed vs altitude
    peak_qalpha_vs_time.png     peak q*alpha vs when the gust hits, per half-width and strength

Usage (from Sockeye/):  .venv/bin/python gust_sweep.py
Units: config and outputs in ft, ft/s, psi (q*alpha in psi*deg). Internally SI, since RocketPy is SI.

LIMITS: the NASA tables are generic in-flight turbulence criteria for launch-vehicle design, not
Midland-specific statistics; no site-specific gust-aloft climatology was found. Below 1 km
(3,281 ft) MSL the 1 km row is used (the tables start at 1 km). Rigid rocket, frozen gust in altitude. First-order
load input only. Flight-critical structure needs real load cases and review sign-off.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rocketpy import Flight

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sockeye                     # noqa: E402
import mc_wind_aoa as M            # noqa: E402  (wind_profile, apply_wind, build_base_env)

FT, FPS, PSI = M.FT, M.FPS, M.PSI

# =============================================================================== CONFIG
# Gust centre placed where the nominal flight is at these times [s]. "rail" = rail-exit height.
GUST_TIMES = ["rail", 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30]
GUST_HALF_WIDTHS_FT = [100, 200, 300, 500, 1000]  # ft (NASA tables cover ~100-1000 ft)
STRENGTHS = ["moderate", "severe", "classical", "max"]
MAX_GUST_FPS = 75.0                                # ft/s, fixed upper-bound gust ("max")
STRENGTH_LABELS = {"moderate": "NASA moderate (1% risk)", "severe": "NASA severe (1% risk)",
                   "classical": "classical 29.5 ft/s", "max": f"max {MAX_GUST_FPS:.0f} ft/s"}
GUST_TOWARD_DEG = 0.0                              # blows toward north = perpendicular to the east launch
RESPONSE_WINDOW = 3.0                              # s after leaving the gust to look for the peak
OUT_DIR = HERE / "results" / "gust_sweep"

# NASA/TM-2016-218229 (Natural Environments Definition for Design), discrete longitudinal gust
# magnitude [m/s] at the 1% risk level of exceedance. Rows: altitude [km]; columns: half-width [m].
NASA_ALT_KM = np.array([1, 2, 4, 6, 8, 10, 12], float)
NASA_DM = np.array([30, 60, 90, 120, 150, 180, 210, 240, 270, 300], float)
NASA_SEVERE = np.array([   # Table 51
    [2.65, 3.68, 4.43, 5.03, 5.53, 5.95, 6.32, 6.65, 6.94, 7.20],
    [2.84, 3.95, 4.77, 5.42, 5.96, 6.43, 6.84, 7.20, 7.52, 7.81],
    [3.81, 5.31, 6.41, 7.30, 8.05, 8.69, 9.26, 9.77, 10.23, 10.64],
    [4.37, 6.09, 7.35, 8.37, 9.23, 9.98, 10.63, 11.21, 11.74, 12.21],
    [4.63, 6.45, 7.79, 8.88, 9.79, 10.58, 11.27, 11.89, 12.44, 12.94],
    [4.34, 6.06, 7.34, 8.37, 9.25, 10.02, 10.70, 11.30, 11.85, 12.36],
    [3.68, 5.16, 6.27, 7.18, 7.96, 8.65, 9.27, 9.83, 10.35, 10.82],
])
NASA_MODERATE = np.array([  # Table 53
    [1.12, 1.56, 1.87, 2.13, 2.34, 2.52, 2.68, 2.81, 2.94, 3.05],
    [1.08, 1.50, 1.81, 2.05, 2.26, 2.44, 2.59, 2.73, 2.85, 2.96],
    [1.24, 1.73, 2.09, 2.39, 2.63, 2.84, 3.03, 3.19, 3.34, 3.48],
    [1.30, 1.81, 2.19, 2.49, 2.75, 2.97, 3.16, 3.34, 3.49, 3.63],
    [1.31, 1.83, 2.21, 2.51, 2.77, 3.00, 3.19, 3.37, 3.52, 3.67],
    [1.25, 1.75, 2.12, 2.42, 2.67, 2.89, 3.09, 3.27, 3.42, 3.57],
    [1.15, 1.62, 1.96, 2.25, 2.49, 2.71, 2.90, 3.08, 3.24, 3.39],
])
CLASSICAL_MS = 9.0         # NASA Apollo/Shuttle discrete gust, 60-300 m wavelength
# ==========================================================================================


def gust_magnitude_fps(strength, alt_msl_ft, d_ft):
    """Gust magnitude [ft/s] at altitude [ft MSL] and half-width [ft]. NASA tables (metric) interpolated
    bilinearly in altitude and half-width, clamped to the table edges (below 1 km the 1 km row is used)."""
    if strength == "classical":
        return CLASSICAL_MS * FPS
    if strength == "max":
        return MAX_GUST_FPS
    tab = {"severe": NASA_SEVERE, "moderate": NASA_MODERATE}[strength]
    a = float(np.clip(alt_msl_ft * FT / 1000, NASA_ALT_KM[0], NASA_ALT_KM[-1]))
    d = float(np.clip(d_ft * FT, NASA_DM[0], NASA_DM[-1]))
    by_alt = np.array([np.interp(d, NASA_DM, row) for row in tab])
    return float(np.interp(a, NASA_ALT_KM, by_alt)) * FPS


def nominal():
    f = Flight(rocket=sockeye.rocket, environment=sockeye.env, rail_length=sockeye.RAIL_LENGTH,
               inclination=sockeye.INCLINATION, heading=sockeye.HEADING,
               terminate_on_apogee=True, max_time=600, max_time_step=M.MAX_TIME_STEP)
    return f


def gust_points(nom):
    """For each entry in GUST_TIMES: label, time [s], altitude [ft AGL], speed [ft/s], Mach, q [psi]."""
    pts = []
    for g in GUST_TIMES:
        t = nom.out_of_rail_time if g == "rail" else float(g)
        if t >= nom.apogee_time:
            continue
        h = float(nom.z(t) - sockeye.ELEVATION)
        pts.append(dict(label=str(g), t=t, alt_agl_ft=h / FT, v_fps=float(nom.speed(t)) * FPS,
                        mach=float(nom.mach_number(t)), q_psi=float(nom.dynamic_pressure(t)) / PSI))
    return pts


def fly_gust(A_ms, d_m, hc_agl):            # SI in, RocketPy Flight out
    env = M.build_base_env()
    u, v, info = M.wind_profile(0.0, 0.0, turb_noise=None, gust=(A_ms, d_m, hc_agl, GUST_TOWARD_DEG))
    M.apply_wind(env, u, v, info)
    return Flight(rocket=sockeye.rocket, environment=env, rail_length=sockeye.RAIL_LENGTH,
                  inclination=sockeye.INCLINATION, heading=sockeye.HEADING,
                  terminate_on_apogee=True, max_time=600, max_time_step=M.MAX_TIME_STEP)


def response(f, hc_agl, d_m):
    """Peak AoA and q*alpha from entering the gust to RESPONSE_WINDOW s after leaving it.
    hc_agl, d_m in metres (internal); results in US units."""
    t, a, q, mach, z = M._series(f)
    h0, h1 = hc_agl - d_m, hc_agl + d_m
    t_in = t[np.argmax(z >= h0)] if (z >= h0).any() else t[0]
    t_out = t[np.argmax(z >= h1)] if (z >= h1).any() else t[-1]
    w = (t >= t_in) & (t <= t_out + RESPONSE_WINDOW)
    if not w.any():
        return None
    ia, iq = np.flatnonzero(w)[np.argmax(a[w])], np.flatnonzero(w)[np.argmax((q * a)[w])]
    return dict(t_in=float(t_in), t_out=float(t_out), crossing_s=float(t_out - t_in),
                peak_aoa=float(a[ia]), peak_aoa_t=float(t[ia]),
                peak_qalpha_psideg=float(q[iq] * a[iq]) / PSI, peak_qalpha_t=float(t[iq]),
                peak_qalpha_q_psi=float(q[iq]) / PSI, peak_qalpha_mach=float(mach[iq]),
                peak_qalpha_aoa=float(a[iq]))


def run(verbose=True):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nom = nominal()
    pts = gust_points(nom)
    rows = []
    n = len(pts) * len(GUST_HALF_WIDTHS_FT) * len(STRENGTHS)
    k = 0
    for p in pts:
        for d in GUST_HALF_WIDTHS_FT:
            for s in STRENGTHS:
                k += 1
                A = gust_magnitude_fps(s, p["alt_agl_ft"] + sockeye.ELEVATION / FT, d)
                hc = max(p["alt_agl_ft"], 0.0)
                r = response(fly_gust(A * FT, d * FT, hc * FT), hc * FT, d * FT)
                if r is None:
                    continue
                rows.append(dict(gust_time=p["label"], t_nominal=p["t"], alt_agl_ft=p["alt_agl_ft"],
                                 mach_nominal=p["mach"], q_nominal_psi=p["q_psi"], half_width_ft=d,
                                 strength=s, gust_fps=A, **r,
                                 qalpha_per_fps=r["peak_qalpha_psideg"] / A,     # psi*deg per ft/s of gust
                                 aoa_per_fps=r["peak_aoa"] / A))                  # deg per ft/s of gust
                if verbose:
                    print(f"\r{k}/{n}  t={p['label']:>4s} d={d:4d} ft {s:9s} A={A:5.1f} ft/s -> "
                          f"AoA {r['peak_aoa']:5.2f} deg, q*a {r['peak_qalpha_psideg']:5.1f} psi*deg", end="")
    if verbose:
        print()
    with open(OUT_DIR / "gust_sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows, nom


def load():
    with open(OUT_DIR / "gust_sweep.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k not in ("gust_time", "strength"):
                r[k] = float(v)
    return rows


def summary(rows):
    print(f"{'strength':10s}{'peak q*a [psi*deg]':>20s}{'at t [s]':>10s}{'d [ft]':>8s}{'gust [ft/s]':>13s}"
          f"{'AoA there':>11s}{'Mach':>6s}  |{'peak AoA [deg]':>16s}{'at t':>6s}{'d [ft]':>8s}")
    for s in STRENGTHS:
        sr = [r for r in rows if r["strength"] == s]
        rq = max(sr, key=lambda r: r["peak_qalpha_psideg"])
        ra = max(sr, key=lambda r: r["peak_aoa"])
        print(f"{s:10s}{rq['peak_qalpha_psideg']:20.1f}{rq['gust_time']:>10s}{rq['half_width_ft']:8.0f}"
              f"{rq['gust_fps']:13.1f}{rq['peak_qalpha_aoa']:11.2f}{rq['peak_qalpha_mach']:6.2f}  |"
              f"{ra['peak_aoa']:16.2f}{ra['gust_time']:>6s}{ra['half_width_ft']:8.0f}")


def plots(rows, save=True):
    """Result plots; saved to OUT_DIR. Returns {name: figure}.
      gust_profiles          every gust in the sweep vs altitude
      peak_qalpha_vs_time    peak q*alpha vs when the gust hits, one panel per strength"""
    figs = {"gust_profiles": plot_gust_profiles(rows)}

    ds = sorted({r["half_width_ft"] for r in rows})
    fig, ax = plt.subplots(1, len(STRENGTHS), figsize=(4.2 * len(STRENGTHS), 3.6))
    for a_, s in zip(np.atleast_1d(ax), STRENGTHS):
        for d in ds:
            sr = [r for r in rows if r["strength"] == s and r["half_width_ft"] == d]
            a_.plot([r["t_nominal"] for r in sr], [r["peak_qalpha_psideg"] for r in sr], "o-", ms=3,
                    label=f"{d:.0f} ft")
        a_.axvline(sockeye.motor.burn_out_time, color="k", ls=":", lw=1)
        a_.set(title=STRENGTH_LABELS.get(s, s), xlabel="when the gust hits [s after launch]")
        a_.grid(alpha=.3)
    np.atleast_1d(ax)[0].set_ylabel("peak q·α [psi·deg]")
    np.atleast_1d(ax)[0].legend(title="gust half-width", fontsize=8)
    fig.tight_layout()
    figs["peak_qalpha_vs_time"] = fig

    if save:
        for name, f in figs.items():
            f.savefig(OUT_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    return figs


def gust_shape(h, centre, d, amp):
    """1-cosine gust speed at altitudes h (same shape as mc_wind_aoa.wind_profile; any consistent units)."""
    x = h - (centre - d)
    return np.where((x >= 0) & (x <= 2 * d), amp / 2 * (1 - np.cos(np.pi * x / d)), 0.0)


def plot_gust_profiles(rows):
    """Every gust in the sweep as gust speed vs altitude: one panel per strength, colour = half-width.
    Each run flies exactly one of these curves."""
    ds = sorted({r["half_width_ft"] for r in rows})
    colors = {d: plt.cm.viridis(i / max(len(ds) - 1, 1)) for i, d in enumerate(ds)}
    h = np.linspace(0, max(r["alt_agl_ft"] for r in rows) + max(ds) + 300, 4000)

    fig, ax = plt.subplots(1, len(STRENGTHS), figsize=(4.2 * len(STRENGTHS), 4.6), sharey=True)
    for a_, s in zip(np.atleast_1d(ax), STRENGTHS):
        for r in rows:
            if r["strength"] != s:
                continue
            g = gust_shape(h, r["alt_agl_ft"], r["half_width_ft"], r["gust_fps"])
            m = g > 0
            a_.plot(g[m], h[m], color=colors[r["half_width_ft"]], lw=1)
        a_.set(title=STRENGTH_LABELS.get(s, s), xlabel="gust speed [ft/s]", ylim=(0, h[-1]))
        a_.set_xlim(left=0)
        a_.grid(alpha=.3)
    np.atleast_1d(ax)[0].set_ylabel("altitude [ft above ground]")
    handles = [plt.Line2D([], [], color=colors[d], lw=2, label=f"{d:.0f} ft") for d in ds]
    np.atleast_1d(ax)[0].legend(handles=handles, title="gust half-width", fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    rows, nom = run()
    print(f"\nresults -> {OUT_DIR}\n")
    summary(rows)
    plots(rows)

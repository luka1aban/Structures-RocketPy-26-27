"""
Checks for misalignment.py against hand calculations, per vehicle. Run before trusting a Monte Carlo.

    cd Sockeye   && .venv/bin/python ../misalignment_check.py sockeye
    cd Steelhead && .venv/bin/python ../misalignment_check.py steelhead

Writes results/misalignment_check.txt in the vehicle folder. Three things are checked:

  1. EQUIVALENCE. The Monte Carlo flies the fin set as 4 individual panels. With zero build errors
     that must be the same rocket as the OpenRocket-matched one: same static margin, same flight in
     a steady 20 ft/s crosswind (apogee, AoA at rail exit, max AoA, AoA at max q), no roll.

  2. THRUST MISALIGNMENT. Still air, a 0.5 deg pitch-plane thrust angle (a TEST input, chosen large so
     the response stands out from solver noise; not a design value). Hand calc, quasi-steady trim:
         alpha_trim(t) = T(t) * e / (q S d CNa SM),     e = L sin(dT)
     the moment balance of Hoult's eq. (22a) without roll. Compared over a window just before
     burnout: RocketPy's mean AoA vs the mean hand-calc trim, and RocketPy's peak vs 2 x trim (an
     undamped rocket released at zero AoA overshoots to twice the trim; Hoult ref. 1).

  3. FIN MISALIGNMENT. Still air, panel 1 canted +0.5 deg and the opposite panel (3) -0.5 deg (TEST
     inputs): roll moments cancel, side forces add. Compared just after burnout (aero-only errors
     trim independently of q, and the rail-exit wobble has died down there). Hand calc:
         alpha_trim = 2 CNa_panel dF (x_cp,fin - x_cg) / (CNa SM d)
     Plus ROLL: all four panels at +0.25 deg. Steady-state strip theory (forcing = damping, each
     chordwise strip at radius Y with chord c(Y)):
         p = V dF * int(c Y dY) / int(c Y^2 dY)
     which does not depend on the lift slope. Bracketed by that value (no body interference) and the
     same times Barrowman's roll forcing/damping interference ratio. The panel model puts each
     panel's force at one CP radius, so it settles at p = V dF / R_cp, a little above strip theory
     (conservative for roll/pitch coupling). RocketPy's fin-SET roll model is printed for reference:
     it comes out ~2x more damped than strip theory, and its cant sign convention is reversed.

  4. JOINT TILT. Still air, nose tilted 0.5 deg relative to the fin can (TEST input). The nose's
     extra normal force CNa_nose * tilt at the nose CP, against the fins' restoring moment:
         alpha_trim = CNa_nose * tilt * (x_cg - x_cp,nose) / (CNa SM d)
     the Cm0_joint term of the team's Pitch-Roll Resonance calculator.

Tolerances are loose (10-15%): the hand calcs are quasi-steady, ignore pitch damping and gravity
turn, and use one Mach number per sample. A miss outside them means the model, signs or
conversions are wrong.
"""
from __future__ import annotations

import importlib
import io
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
VEHICLES = {"sockeye": "Sockeye", "steelhead": "Steelhead"}
TEST_THRUST_DEG = 0.5    # TEST input for check 2 (not a design value)
TEST_FIN_DEG = 0.5       # TEST input for check 3
TEST_ROLL_DEG = 0.25     # TEST input for the roll comparison
TEST_JOINT_DEG = 0.5     # TEST input for check 4
CROSSWIND_FPS = 20.0
FT = 0.3048


def load(vehicle):
    folder = ROOT / VEHICLES[vehicle]
    sys.path[:0] = [str(folder), str(ROOT)]
    M = importlib.import_module("mc_wind_aoa")
    V = importlib.import_module(vehicle)
    return M, V, folder


def fly(M, V, rocket, env):
    from rocketpy import Flight
    return Flight(rocket=rocket, environment=env, rail_length=V.RAIL_LENGTH, inclination=V.INCLINATION,
                  heading=V.HEADING, terminate_on_apogee=True, max_time=600, max_time_step=M.MAX_TIME_STEP)


def calm_env(M):
    return M.build_base_env()              # base env has zero wind


def crosswind_env(M):
    env = M.build_base_env()
    M.apply_wind(env, *M.wind_profile(CROSSWIND_FPS * FT, 0.0))   # from north, rail points east
    return env


def summary(M, V, f):
    t, a, q, mach, z = M._series(f)
    tb = V.motor.burn_out_time
    asc = q >= M.Q_FRAC * q.max()
    return {"apogee AGL [ft]": (f.apogee - f.env.elevation) / FT,
            "AoA rail exit [deg]": float(f.angle_of_attack(f.out_of_rail_time)),
            "max AoA, ascent [deg]": float(a[asc].max()),
            "AoA at max q [deg]": float(a[int(np.argmax(q))]),
            "AoA at burnout [deg]": float(f.angle_of_attack(tb)),
            "max |roll rate| [Hz]": float(np.max(np.abs(np.asarray(f.w3.y_array)))) / (2 * math.pi)}


def pitch_period(V, f, t):
    """Undamped pitch period [s] at t from the nominal rocket's static aero and inertia."""
    k = pitch_stiffness(V, f, [t])[0]
    return 2 * math.pi / math.sqrt(k / float(V.rocket.I_11(t)))


def window_coast(V, f, length=None):
    """Window starting just after burnout, `length` s long (default: 3 pitch periods, at least 1.5 s).
    For AERO-ONLY errors (fin cant, joint tilt) the trim doesn't depend on q, and here the wobble
    started at rail exit has died down; before burnout the CG and margin are still moving fast and
    the low-q start leaves a slowly decaying swing (Steelhead: within ~5% after burnout vs ~20% low
    over the last second of the burn)."""
    tb = V.motor.burn_out_time
    if length is None:
        length = max(1.5, 3 * pitch_period(V, f, tb + 0.1))
    t = np.asarray(f.angle_of_attack.x_array)
    m = (t >= tb + 0.1) & (t <= tb + 0.1 + length)
    return t[m], np.asarray(f.angle_of_attack.y_array)[m]


def window(V, f, before=None, after=-0.05):
    """Window ending just before burnout, `before` s long (default: 2 pitch periods, at least 0.6 s),
    so a mean over it straddles whole oscillation cycles."""
    tb = V.motor.burn_out_time
    if before is None:
        before = max(0.6, 2 * pitch_period(V, f, tb - 0.1))
    t = np.asarray(f.angle_of_attack.x_array)
    m = (t >= max(tb - before, f.out_of_rail_time + 0.2)) & (t <= tb + after)
    return t[m], np.asarray(f.angle_of_attack.y_array)[m]


def pitch_stiffness(V, f, t):
    """q S d CNa SM [N m / rad] at each t, from the NOMINAL rocket's static aero."""
    r = V.rocket
    out = []
    for ti in t:
        mach = float(f.mach_number(ti))
        out.append(float(f.dynamic_pressure(ti)) * r.area * 2 * r.radius * float(r.total_lift_coeff_der(mach))
                   * float(r.stability_margin(mach, ti)))
    return np.array(out)


def chord_at(shape_points, y):
    """Chord of a free-form fin polygon (x chordwise, y spanwise from root) at span station y."""
    pts = list(shape_points) + [shape_points[0]]
    xs = []
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        if (y1 - y) * (y2 - y) <= 0 and y1 != y2:
            xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    return (max(xs) - min(xs)) if len(xs) >= 2 else 0.0


def strip_roll_rate(fin_set, V, cant_deg):
    """Steady roll rate [rad/s] from strip theory (no interference), and int(cY)/int(cY^2) [1/m]."""
    span = max(y for _, y in fin_set.shape_points)
    y = np.linspace(0.0, span, 2001)
    c = np.array([chord_at(fin_set.shape_points, yi) for yi in y])
    Y = fin_set.rocket_radius + y
    k = np.trapezoid(c * Y, y) / np.trapezoid(c * Y ** 2, y)
    return V * math.radians(cant_deg) * k, k


def verdict(err, tol):
    return "PASS" if abs(err) <= tol else "CHECK"


def main(vehicle):
    import misalignment as MIS
    M, V, folder = load(vehicle)
    spec = MIS.Spec(0.0, 0.0, 0.0, lever_arm_at=M.MISALIGN_SPEC.lever_arm_at)
    sr = M.build_stochastic_rocket(spec)
    n = sr.fin_set.n
    ok = True

    print(f"=== {vehicle}: misalignment model checks (RocketPy individual-fin model, {n} panels)\n")
    print(f"thrust lever arm nozzle->CG: liftoff {sr.L_range['liftoff'] / FT:.3f} ft, burnout "
          f"{sr.L_range['burnout'] / FT:.3f} ft ({(sr.L_range['burnout'] / sr.L_range['liftoff'] - 1):+.0%}); "
          f"Monte Carlo uses {spec.lever_arm_at}")
    print(f"panel vs fin-set normal force, 1-10 deg AoA, any roll angle: worst {sr.panel_force_error:.2%}\n")

    # 1. equivalence -------------------------------------------------------------------------
    print(f"1. EQUIVALENCE: fin set vs {n} uncanted panels, steady {CROSSWIND_FPS:g} ft/s crosswind")
    panels = sr.create_nominal()
    print(f"   static margin @ t=0: set {V.rocket.static_margin(0):.4f}  panels {panels.static_margin(0):.4f} cal")
    s_set = summary(M, V, fly(M, V, V.rocket, crosswind_env(M)))
    s_pan = summary(M, V, fly(M, V, panels, crosswind_env(M)))
    print(f"   {'':26s}{'fin set':>10s}{'panels':>10s}{'diff':>9s}")
    for k in s_set:
        a, b = s_set[k], s_pan[k]
        d = (b - a) / a if "roll" not in k and abs(a) > 1e-9 else b - a
        print(f"   {k:26s}{a:10.3f}{b:10.3f}{d:+9.2%}" if "roll" not in k else f"   {k:26s}{a:10.3f}{b:10.3f}{d:+9.3f}")
    # relative for anything >= 0.1 deg / any length; absolute (deg) for near-zero AoAs
    rel = [abs(s_pan[k] / s_set[k] - 1) for k in s_set if "roll" not in k and abs(s_set[k]) >= 0.1]
    ab = [abs(s_pan[k] - s_set[k]) for k in s_set if "roll" not in k and abs(s_set[k]) < 0.1]
    v = "PASS" if max(rel) <= 0.02 and max(ab + [0.0]) <= 0.01 else "CHECK"
    ok &= v == "PASS"
    print(f"   -> worst relative difference {max(rel):.2%} (tol 2%), worst absolute on near-zero AoAs "
          f"{max(ab + [0.0]):.4f} deg (tol 0.01 deg): {v}\n")

    # 2. thrust misalignment -------------------------------------------------------------------
    print(f"2. THRUST MISALIGNMENT: {TEST_THRUST_DEG} deg pitch plane (TEST input), still air, no fin errors")
    d = MIS.Draw(thrust_angle_rad=np.radians([TEST_THRUST_DEG, 0.0]), fin_cant_deg=np.zeros(n))
    r = sr.create_object(d)
    f0 = fly(M, V, V.rocket, calm_env(M))
    f = fly(M, V, r, calm_env(M))
    e = sr.L * math.sin(math.radians(TEST_THRUST_DEG))
    t, a = window(V, f)
    T = np.array([float(V.motor.thrust(ti)) for ti in t])
    trim = np.degrees(T * e / pitch_stiffness(V, f, t))
    _, a0 = window(V, f0)
    print(f"   offset e = L sin(dT) = {e / 0.0254:.4f} in;  window {t[0]:.2f}-{t[-1]:.2f} s (burnout "
          f"{V.motor.burn_out_time:.2f} s, pitch period there {pitch_period(V, f, V.motor.burn_out_time - 0.1):.2f} s)")
    print(f"   nominal rocket, same window: mean AoA {a0.mean():.4f} deg (gravity turn; subtracted below)")
    mean_rp = a.mean() - a0.mean()
    err = mean_rp / trim.mean() - 1
    v = verdict(err, 0.15)
    ok &= v == "PASS"
    print(f"   mean AoA: RocketPy {mean_rp:.4f} deg   hand-calc trim {trim.mean():.4f} deg   ({err:+.1%}, tol 15%): {v}")
    print(f"   peak AoA in window {a.max():.4f} deg = {a.max() / trim.mean():.2f} x the window's mean trim "
          f"(released at 0 AoA it overshoots to ~2x; the swing also carries amplitude from earlier in the "
          f"burn, when q was lower and the trim larger. Hoult: use the envelope)")
    print(f"   roll: max |p| {float(np.max(np.abs(np.asarray(f.w3.y_array)))) / (2 * math.pi):.4f} Hz (should be ~0)\n")

    # 3. fin misalignment ----------------------------------------------------------------------
    print(f"3. FIN MISALIGNMENT: panel 1 +{TEST_FIN_DEG} deg, panel 3 -{TEST_FIN_DEG} deg (TEST inputs), still air")
    cants = np.zeros(n)
    cants[0], cants[n // 2] = TEST_FIN_DEG, -TEST_FIN_DEG
    r = sr.create_object(MIS.Draw(fin_cant_deg=cants))
    f = fly(M, V, r, calm_env(M))
    t, a = window_coast(V, f)
    _, a0c = window_coast(V, f0)
    p1 = MIS.individual_fins(sr.fin_set, cants)[0]
    x_cp_fin = sr.fin_position - V.rocket._csys * p1.cpz      # same convention as Rocket.cp_position
    trim = []
    for ti in t:
        mach = float(f.mach_number(ti))
        l = abs(x_cp_fin - float(V.rocket.center_of_mass(ti)))
        cna = float(V.rocket.total_lift_coeff_der(mach))
        sm = float(V.rocket.stability_margin(mach, ti))
        trim.append(2 * float(p1.clalpha(mach)) * math.radians(TEST_FIN_DEG) * l / (cna * sm * 2 * V.rocket.radius))
    trim = np.degrees(np.array(trim))
    mean_rp = a.mean() - a0c.mean()
    err = mean_rp / trim.mean() - 1
    v = verdict(err, 0.15)
    ok &= v == "PASS"
    print(f"   coast window {t[0]:.2f}-{t[-1]:.2f} s (aero-only error: trim is q-independent)")
    print(f"   fin CP {x_cp_fin:.3f} m from nose; mean AoA: RocketPy {mean_rp:.4f} deg   hand-calc trim "
          f"{trim.mean():.4f} deg   ({err:+.1%}, tol 15%): {v}")
    p_max = float(np.max(np.abs(np.asarray(f.w3.y_array)))) / (2 * math.pi)
    print(f"   roll: max |p| {p_max:.4f} Hz (opposite cants cancel: should be ~0)")

    from rocketpy.rocket.aero_surface import FreeFormFins
    fs = sr.fin_set
    canted_set = FreeFormFins(n=fs.n, shape_points=fs.shape_points, rocket_radius=fs.rocket_radius,
                              cant_angle=TEST_ROLL_DEG, airfoil=fs.airfoil, name="Fins")
    r_set = sr.create_bare()
    r_set.add_surfaces(canted_set, sr.fin_position)
    r_pan = sr.create_object(MIS.Draw(fin_cant_deg=np.full(n, TEST_ROLL_DEG)))
    tb = V.motor.burn_out_time
    f_pan = fly(M, V, r_pan, calm_env(M))
    p_set = abs(float(fly(M, V, r_set, calm_env(M)).w3(tb))) / (2 * math.pi)
    p_pan = abs(float(f_pan.w3(tb))) / (2 * math.pi)
    v_b = float(f_pan.speed(tb))
    p_strip, k = strip_roll_rate(fs, v_b, TEST_ROLL_DEG)
    p_strip /= 2 * math.pi
    p_low = p_strip * fs.roll_forcing_interference_factor / fs.roll_damping_interference_factor
    p_cp = v_b * math.radians(TEST_ROLL_DEG) / float(np.hypot(*list(r_pan.surfaces_cp_to_cdm[
        [s_ for s_, _ in r_pan.aerodynamic_surfaces if type(s_).__name__ == "FreeFormFin"][0]])[:2])) / (2 * math.pi)
    print(f"   all panels +{TEST_ROLL_DEG} deg, |roll rate| at burnout (V = {v_b:.0f} m/s):")
    print(f"     panels (Monte Carlo model)   {p_pan:.3f} Hz   (steady-state V dF / R_cp = {p_cp:.3f} Hz)")
    print(f"     strip theory, steady state   {p_low:.3f} - {p_strip:.3f} Hz  (with / without Barrowman roll "
          f"interference ratio {fs.roll_forcing_interference_factor / fs.roll_damping_interference_factor:.3f})")
    print(f"     RocketPy fin-set model       {p_set:.3f} Hz   (reference only; ~2x more damped than strip theory)")
    v = "PASS" if 0.9 * p_low <= p_cp <= 1.25 * p_strip else "CHECK"
    ok &= v == "PASS"
    print(f"   panel steady state vs strip theory: {p_cp / p_strip - 1:+.0%} / {p_cp / p_low - 1:+.0%} "
          f"(accept 0.9 x low .. 1.25 x high): {v}  -> roll/pitch ratios in the Monte Carlo lean HIGH\n")

    # 4. joint tilt ----------------------------------------------------------------------------
    print(f"4. JOINT TILT: nose tilted {TEST_JOINT_DEG} deg (pitch plane, TEST input), still air")
    r = sr.create_object(MIS.Draw(fin_cant_deg=np.zeros(n), joint_tilt_rad=np.radians([[TEST_JOINT_DEG, 0.0]])))
    f = fly(M, V, r, calm_env(M))
    t, a = window_coast(V, f)
    nose, x_cp_nose = MIS.find_nose(V.rocket)
    trim = []
    for ti in t:
        mach = float(f.mach_number(ti))
        l = abs(float(V.rocket.center_of_mass(ti)) - x_cp_nose)
        trim.append(float(nose.clalpha(mach)) * math.radians(TEST_JOINT_DEG) * l
                    / (float(V.rocket.total_lift_coeff_der(mach)) * float(V.rocket.stability_margin(mach, ti))
                       * 2 * V.rocket.radius))
    trim = np.degrees(np.array(trim))
    mean_rp = a.mean() - a0c.mean()
    err = mean_rp / trim.mean() - 1
    v = verdict(err, 0.15)
    ok &= v == "PASS"
    print(f"   coast window {t[0]:.2f}-{t[-1]:.2f} s")
    print(f"   nose CP {x_cp_nose:.3f} m from nose tip, CNa_nose {float(nose.clalpha(0.5)):.2f}/rad; mean AoA: "
          f"RocketPy {mean_rp:.4f} deg   hand-calc trim {trim.mean():.4f} deg   ({err:+.1%}, tol 15%): {v}")
    print(f"   static margin with the tilt surface: {r.static_margin(0):.4f} cal (nominal {V.rocket.static_margin(0):.4f})\n")

    print("ALL CHECKS PASS" if ok else "SOME CHECKS OUTSIDE TOLERANCE: investigate before using the Monte Carlo")
    return ok


if __name__ == "__main__":
    veh = (sys.argv[1] if len(sys.argv) > 1 else "").lower()
    if veh not in VEHICLES:
        sys.exit(f"usage: misalignment_check.py {{{'|'.join(VEHICLES)}}}")
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    with redirect_stdout(Tee()):
        ok = main(veh)
    out = ROOT / VEHICLES[veh] / "results" / "misalignment_check.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(buf.getvalue())
    print(f"-> {out}")
    sys.exit(0 if ok else 1)

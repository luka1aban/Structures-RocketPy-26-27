"""
Back out the numbers steelhead.py needs from an OpenRocket file's saved sims.

    python ork_fit.py "../openrocket/11.23.26 Steelhead.ork"

Prints, per saved sim (one per motor configuration): dry mass / CG / inertia, motor dry and propellant
masses and CGs, thrust summary, pad atmosphere and the (Mach, Cd) table; writes each sim's thrust curve
to data/thrust_<sim name>.csv. Copy the printed values into steelhead.py's CASES.

Method (the same as the original 10.26.26 model, written down so it can be repeated):
  * dry mass       = OR total mass - OR motor mass (constant to 1 g over the flight)
  * dry CG         = the .ork component tree (../ork.py, vendored from LoadsSolver), with OpenRocket's 0.85
                     volume factor for airfoil-section fins (the tree reader does not apply it)
  * motor CGs      = motor dry CG from the post-burnout OR CG; propellant CG by least squares on the
                     OR CG history during the burn (RocketPy's GenericMotor keeps both fixed)
  * dry inertia    = least-squares on the OR longitudinal MOI over the ascent, with the motor and
                     propellant as solid cylinders the size of the motor (what OpenRocket does)
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # repo root: ork.py (vendored from LoadsSolver/sarp_loads)
import ork  # noqa: E402

AIRFOIL_VOLUME = 0.85     # OpenRocket FinSet.CrossSection.AIRFOIL volume factor (SQUARE 1.0, ROUNDED 0.99)


def fit(path):
    v = ork.load(path)
    root = ork._load_root(path)
    airfoil = {e.findtext("name"): (e.findtext("crosssection") or "").strip() == "airfoil"
               for tag in ork.FIN_TAGS for e in root.iter(tag)}
    m_tree = cg_tree = 0.0
    for p in v.parts:
        m = p.mass * (AIRFOIL_VOLUME if airfoil.get(p.name) else 1.0)
        m_tree += m
        cg_tree += m * p.cg
    x_dry = cg_tree / m_tree
    out = {}
    for s in v.sims:
        if not s.data:
            continue
        d, ev = s.data, s.events
        t, M, mm, cg, I = d["Time"], d["Mass"], d["Motor mass"], d["CG location"], d["Longitudinal moment of inertia"]
        mot = v.motor(s.configid)
        R, Lm = mot.diameter / 2, mot.length
        asc = t < ev["apogee"][0]
        m_dry = float(np.median(M - mm))
        th = d["Thrust"]
        on = np.flatnonzero(th > 0)
        t_bo = float(t[on[-1]])
        post = asc & (t > t_bo + 0.05)
        mb = float(np.median(mm[post]))
        x_md = float(np.median(((M * cg - m_dry * x_dry - 0) / mm)[post]))       # motor dry CG, m from nose tip
        burn = asc & (mm > mb + 1e-3)
        y = (M * cg - m_dry * x_dry - mb * x_md)[burn]
        x_p = float(np.sum(y * (mm - mb)[burn]) / np.sum((mm - mb)[burn] ** 2))   # propellant CG, m from tip
        cg_rec = (m_dry * x_dry + mb * x_md + (mm - mb) * x_p) / M
        cyl = (3 * R**2 + Lm**2) / 12
        I_dry = I - m_dry * (x_dry - cg) ** 2 - mm * cyl - mb * (x_md - cg) ** 2 - (mm - mb) * (x_p - cg) ** 2
        I_dry_fit = float(np.median(I_dry[asc]))
        # thrust curve (zero at t=0, every OR sample during the burn, zero one step after)
        tc = [(0.0, 0.0)] + [(float(t[k]), float(th[k])) for k in on]
        if tc[-1][1] > 0:
            tc.append((round(tc[-1][0] + 0.01, 4), 0.0))
        name = re.sub(r"[^a-z0-9]+", "_", s.name.lower()).strip("_")
        fn = HERE / "data" / f"thrust_{name}.csv"
        with open(fn, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["# time_s", "thrust_N", f"OpenRocket sim '{s.name}', {Path(path).name}"])
            w.writerows(tc)
        h, T, P = d["Altitude"], d["Air temperature"], d["Air pressure"]
        lapse = -float(np.polyfit(h[asc], T[asc], 1)[0])
        Mn, Cd = d["Mach number"], d["Drag coefficient"]
        a2 = asc & (t > 0.05)
        cd = []
        for b in np.arange(0.0, Mn[a2].max() + 1e-9, 0.05):
            sel = a2 & (np.abs(Mn - b) < 0.01)
            if sel.any():
                cd.append((round(float(b), 2), round(float(np.mean(Cd[sel])), 4)))
        k = int(np.argmax(Mn[a2]))
        cd.append((round(float(Mn[a2][k]), 3), round(float(Cd[a2][k]), 4)))
        chutes = [(e.findtext("name"), e) for e in root.iter("parachute")]
        out[s.name] = dict(
            config=s.configid, motor=mot.designation, motor_length=Lm, motor_radius=R, nozzle_tip=mot.aft_tip,
            m_dry=m_dry, x_dry=x_dry, I_dry=I_dry_fit, I_dry_spread=float(np.ptp(I_dry[asc])),
            m_motor0=float(mm[0]), m_motor_dry=mb, cg_motor_dry_from_nozzle=mot.aft_tip - x_md,
            cg_prop_from_nozzle=mot.aft_tip - x_p, cg_err_max_m=float(np.abs(cg_rec - cg)[asc].max()),
            burn_time=t_bo, impulse=float(np.trapezoid(th, t)), thrust_max=float(th.max()), thrust_file=fn.name,
            T0=float(T[0]), P0=float(P[0]), lapse=lapse, cd=cd, conditions=s.conditions, summary=s.summary, events=ev,
            tree_mass=m_tree,
        )
    return v, out


if __name__ == "__main__":
    v, out = fit(sys.argv[1])
    print(f"{Path(sys.argv[1]).name}: length {v.length:.5f} m, ref radius {v.ref_radius:.6f} m")
    for b in v.bodies:
        print(f"  body {b[0]:20s} {b[1]:9s} top {b[2]:.5f} length {b[3]:.5f}")
    for f in v.fins:
        print(f"  fins {f['name']}: n={f['count']} root LE {f['root_le_tip']:.5f} points {f['points']} t={f['thickness']}")
    for name, o in out.items():
        print(f"\n== {name}")
        for k, val in o.items():
            print(f"  {k}: {val}")

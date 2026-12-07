"""
Steelhead (SARP liquid) - RocketPy model matching OpenRocket.

Source: "11.23.26 Steelhead.ork" (added 2026-11-30), OpenRocket 24.12. The file has two motor
configurations, each with one up-to-date sim at FAR:
    "lower"  SARP-LIQUID-LOWER, sim "Lower Lim at FAR": 3.2 s burn, 3.8 kN peak, 10.36 kN*s
    "upper"  SARP-LIQUID-UPPER, sim "Upper Lim at FAR": 1.7 s burn, 10.5 kN peak, 9.15 kN*s
CASE picks one (default "lower"; set the environment variable STEELHEAD_CASE=upper to switch).
"lower" is the one the wind / AoA Monte Carlo uses: it reaches the higher max q (4.75 vs 4.21 psi in
OpenRocket) and leaves the rail slower (44 vs 63 m/s), so it is the bending (LC-02) case. "upper" is
the peak-thrust (LC-01) case.

Geometry from the .ork; mass properties, thrust and drag from each sim's saved data, backed out by
ork_fit.py (run it again when the .ork changes). Coordinates: metres from the nose tip
(nose_to_tail), same as OpenRocket.

Run this file to compare with OpenRocket (`python steelhead.py`, or STEELHEAD_CASE=upper python steelhead.py).

What changed from "10.26.26 Steelhead Assembly.ork" (Simulation 3): nose 24 -> 26 in, deployable
cover 11.5 -> 11 in, piston tank 25.2 -> 21.6 in (mass override 7 -> 14 lb, its two bulkheads now 0),
fin can 24 -> 24.5 in, overall length 136.7 -> 135.1 in; fins span 5.5 -> 6.5 in, root 9.5 -> 11 in,
0.20 -> 0.30 in thick with an airfoil section; dry mass 30.69 -> 32.51 kg; new engine (two thrust
bounds, 1.165 m motor instead of 1.25 m); launch site now FAR (609.6 m) with a 10.8 m rail.

Import `env`, `motor`, `rocket` from this file for other sims / Monte Carlo.
"""
import csv
import os
from pathlib import Path

from rocketpy import Environment, GenericMotor, Rocket, Flight

HERE = Path(__file__).resolve().parent
ORK = "11.23.26 Steelhead.ork"

# ----------------------------------------------------------------------------- motor configurations
# Values printed by ork_fit.py. Motor dry / propellant CGs are metres from the nozzle exit; the dry
# motor CG on "lower" sits aft of the nozzle because that is where OpenRocket's empty-motor CG puts it
# (an artifact of the motor file, 0.19 kg; kept so the coast CG matches OpenRocket to < 1 mm).
CASES = {
    "lower": dict(
        sim="Lower Lim at FAR", motor="SARP-LIQUID-LOWER", thrust_file="thrust_lower_lim_at_far.csv",
        burn_time=3.22, m_motor0=5.911, m_motor_dry=0.193,
        cg_motor_dry=-0.6061, cg_prop=0.3014,
        I_dry=27.015,              # kg*m^2 about the dry CG, fit to OR's MOI over the ascent (spread 0.76)
        rail=10.8, drogue_alt=762.0,
        cd=[(0.0, 0.476), (0.1, 0.474), (0.15, 0.4755), (0.2, 0.4782), (0.25, 0.4814), (0.3, 0.4854),
            (0.35, 0.4903), (0.4, 0.4961), (0.45, 0.5028), (0.5, 0.5104), (0.55, 0.5195), (0.6, 0.5298),
            (0.65, 0.5416), (0.7, 0.5558), (0.721, 0.562)],
        OR=dict(apogee=2642.251, t_apogee=23.491, v_max=249.145, mach_max=0.721, v_rail=44.007,
                t_final=177.225, v_impact=13.483, q_max=32759.0),
    ),
    "upper": dict(
        sim="Upper Lim at FAR", motor="SARP-LIQUID-UPPER", thrust_file="thrust_upper_lim_at_far.csv",
        burn_time=1.73, m_motor0=5.521, m_motor_dry=0.606,
        cg_motor_dry=0.1543, cg_prop=0.2610,
        I_dry=27.153,              # spread 0.41
        rail=10.795, drogue_alt=1524.0,   # this configuration's drogue deploys at 1524 m (5,000 ft) AGL
        cd=[(0.0, 0.4754), (0.1, 0.4739), (0.15, 0.4756), (0.2, 0.4781), (0.25, 0.4814), (0.3, 0.4854),
            (0.35, 0.4904), (0.4, 0.4961), (0.45, 0.5028), (0.5, 0.5104), (0.55, 0.5194), (0.6, 0.53),
            (0.65, 0.5416), (0.672, 0.547)],
        OR=dict(apogee=2258.11, t_apogee=21.101, v_max=232.78, mach_max=0.672, v_rail=62.906,
                t_final=168.188, v_impact=13.568, q_max=29044.0),
    ),
}
CASE = os.environ.get("STEELHEAD_CASE", "lower").lower()
C = CASES[CASE]

# ----------------------------------------------------------------------------- Environment
# Both OR sims: FAR, 609.6 m (2,000 ft) pad, no wind, 299.82 K and 94,260 Pa at the pad,
# lapse 0.0080 K/m (fit to the sim's temperature column).
ELEVATION = 609.6
env = Environment(latitude=35.347, longitude=-117.808, elevation=ELEVATION)
T0, P0, LAPSE = 299.817, 94260.0, 0.0080
_h = range(int(ELEVATION) - 500, int(ELEVATION) + 12001, 100)   # sampled table so RocketPy can invert p(h)
_T = [(h, T0 - LAPSE * (h - ELEVATION)) for h in _h]
_p = [(h, P0 * (T / T0) ** (9.80665 / (287.0531 * LAPSE))) for h, T in _T]
env.set_atmospheric_model(type="custom_atmosphere", pressure=_p, temperature=_T, wind_u=0.0, wind_v=0.0)

# ----------------------------------------------------------------------------- Motor
# Modeled like OpenRocket does: cylinder inertia the size of the motor; fixed dry and propellant CGs.
# (Swap for rocketpy.LiquidMotor once tank/mass-flow data exist.)
with open(HERE / "data" / C["thrust_file"]) as fh:
    THRUST = [(float(r[0]), float(r[1])) for r in csv.reader(fh) if r and not r[0].startswith("#")]
MOTOR_LENGTH, MOTOR_RADIUS = 1.165213, 0.07493
_md = C["m_motor_dry"]
motor = GenericMotor(
    thrust_source=THRUST,
    burn_time=C["burn_time"],
    chamber_radius=MOTOR_RADIUS,
    chamber_height=MOTOR_LENGTH,
    chamber_position=C["cg_prop"],
    propellant_initial_mass=C["m_motor0"] - _md,
    nozzle_radius=0.85 * MOTOR_RADIUS,  # PLACEHOLDER (0.85 x chamber radius), not in the .ork
    dry_mass=_md,
    center_of_dry_mass_position=C["cg_motor_dry"],
    dry_inertia=(_md * (3 * MOTOR_RADIUS**2 + MOTOR_LENGTH**2) / 12,) * 2 + (_md * MOTOR_RADIUS**2 / 2,),
    nozzle_position=0,
    coordinate_system_orientation="nozzle_to_combustion_chamber",
)

# ----------------------------------------------------------------------------- Rocket
CD = C["cd"]  # (Mach, Cd) from the OR sim; power-on and power-off differ by <0.3%, so one curve.
# Only valid to the sim's max Mach; RocketPy holds Cd constant beyond.

RADIUS = 0.077724
rocket = Rocket(
    radius=RADIUS,
    mass=32.512,                         # without motor, incl. recovery (OR sim; = .ork tree with airfoil fins)
    inertia=(C["I_dry"], C["I_dry"], 0.1314),   # about dry CG, kg*m^2; roll from OR rotational MOI minus motor
    power_off_drag=CD,
    power_on_drag=CD,
    center_of_mass_without_motor=2.10862,
    coordinate_system_orientation="nose_to_tail",
)
rocket.add_motor(motor, position=3.43154)  # nozzle exit = aft end of Fin Can
rocket.add_nose(length=0.6604, kind="lvhaack", position=0.0, base_radius=RADIUS)
rocket.add_free_form_fins(
    n=4,
    shape_points=[(0.0, 0.0), (0.1905, 0.1651), (0.2921, 0.1651), (0.2794, 0.0)],
    position=3.12933,                    # root leading edge
    radius=RADIUS,
)  # the .ork's airfoil section only changes OR's drag and fin mass; both are already in CD and mass
# RocketPy REPLACES the active CdS at each event; OR keeps earlier chutes open,
# so the second chute's cd_s is the combined value (1.8096 + 1.4111).
rocket.add_parachute("Main Parachute", cd_s=1.8096, trigger="apogee")         # 1.22 m, Cd 1.55
rocket.add_parachute("Drogue Parachute", cd_s=3.2206, trigger=C["drogue_alt"])  # 1.50 m, Cd 0.8 (OR auto)

# ----------------------------------------------------------------------------- Flight (OR sim)
RAIL_LENGTH, INCLINATION, HEADING = C["rail"], 87.0, 90.0  # 3 deg off vertical, toward the east

if __name__ == "__main__":
    flight = Flight(rocket=rocket, environment=env, rail_length=RAIL_LENGTH,
                    inclination=INCLINATION, heading=HEADING, max_time=1200)
    o = C["OR"]
    rows = [
        ("apogee AGL [m]", o["apogee"], flight.apogee - env.elevation),
        ("time to apogee [s]", o["t_apogee"], flight.apogee_time),
        ("max speed [m/s]", o["v_max"], flight.max_speed),
        ("max Mach", o["mach_max"], flight.max_mach_number),
        ("max q [Pa]", o["q_max"], flight.max_dynamic_pressure),
        ("rail exit speed [m/s]", o["v_rail"], flight.out_of_rail_velocity),
        ("flight time [s]", o["t_final"], flight.t_final),
        ("ground hit [m/s]", o["v_impact"], abs(flight.impact_velocity)),
    ]
    print(f"case '{CASE}' ({C['sim']}, {ORK})")
    print(f"{'':24s}{'OpenRocket':>11s}{'RocketPy':>11s}{'diff':>8s}")
    for name, a, b in rows:
        print(f"{name:24s}{a:11.3f}{b:11.3f}{(b / a - 1) * 100:+7.2f}%")

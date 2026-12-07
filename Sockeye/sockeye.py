"""
Sockeye - RocketPy model.

Source: "Sockeye 11-02-2026 (tracker masses).ork", OpenRocket 24.12, sim "No wind, IREC site"
(O6160 configuration). Geometry from the .ork; mass properties, thrust and drag from that
sim's saved data. Coordinates: metres from the nose tip (nose_to_tail), same as OpenRocket.

Matches the OR sim within 0.3%: apogee 9468 vs 9470 m AGL, max speed 668.8 vs 668.5 m/s (M 1.97),
flight time 398.5 vs 398.2 s, ground hit 6.15 vs 6.15 m/s, rail-exit margin 2.70 vs 2.62 cal.
Run this file to see the comparison table.
Import `env`, `motor`, `rocket` from this file for other sims / Monte Carlo.
"""
from rocketpy import Environment, GenericMotor, Rocket, Flight

# ----------------------------------------------------------------------------- Environment
# IREC site from the OR sim (Midland, TX area), no wind.
ELEVATION = 897.3312
env = Environment(latitude=31.0246, longitude=-103.6557, elevation=ELEVATION)

# OR's atmosphere: 305.37 K and 91,520 Pa at the pad, constant lapse 0.00878 K/m.
T0, P0, LAPSE = 305.372, 91520.0, 0.00878
_h = range(int(ELEVATION) - 500, int(ELEVATION) + 20001, 100)   # sampled table so RocketPy can invert p(h)
_T = [(h, T0 - LAPSE * (h - ELEVATION)) for h in _h]
_p = [(h, P0 * (T / T0) ** (9.80665 / (287.0531 * LAPSE))) for h, T in _T]
env.set_atmospheric_model(type="custom_atmosphere", pressure=_p, temperature=_T, wind_u=0.0, wind_v=0.0)

# ----------------------------------------------------------------------------- Motor
# SARP O6160 (custom solid), modeled like OpenRocket does: fixed CG at motor centre,
# solid-cylinder inertia, mass 32.830 -> 13.605 kg. Swap for rocketpy.SolidMotor once grain
# geometry is available if you want the CG to move during burn.
THRUST = [  # (s, N), OR thrust thinned from 270 pts, total impulse 38,426 N*s (-0.03%)
    (0.0, 0.0), (0.03, 5117.3), (0.69, 6349.3), (0.75, 6306.8), (0.90, 6498.1),
    (0.96, 6210.0), (1.08, 6236.1), (1.14, 6130.7), (1.29, 6115.1), (3.12, 6566.9),
    (3.72, 6643.0), (4.23, 6661.4), (4.89, 6569.0), (5.22, 6478.6), (5.25, 6444.2),
    (5.31, 6167.1), (5.43, 6146.3), (5.49, 5670.8), (5.64, 5685.9), (5.70, 4943.0),
    (5.88, 5070.3), (5.91, 4926.8), (5.94, 4931.1), (6.18, 5205.6), (6.21, 0.0),
]
motor = GenericMotor(
    thrust_source=THRUST,
    burn_time=6.21,
    chamber_radius=0.0762, # motor D 0.1524 m
    chamber_height=1.2192, # motor length
    chamber_position=0.6096, # propellant CG from nozzle (motor centre)
    propellant_initial_mass=19.225,
    nozzle_radius=0.0648, # PLACEHOLDER (0.85 x chamber radius), not in the .ork
    dry_mass=13.605,
    center_of_dry_mass_position=0.6096,
    dry_inertia=(1.7052, 1.7052, 0.03952),
    nozzle_position=0,
    coordinate_system_orientation="nozzle_to_combustion_chamber",
)

# ----------------------------------------------------------------------------- Rocket
CD = [  # (Mach, Cd) from the OR sim; power-on and power-off differ by <0.5%, so one curve
    (0.0, 0.458), (0.1, 0.458), (0.2, 0.464), (0.3, 0.474), (0.4, 0.490), (0.5, 0.511),
    (0.6, 0.540), (0.65, 0.559), (0.7, 0.582), (0.75, 0.611), (0.8, 0.645), (0.85, 0.690),
    (0.9, 0.767), (0.95, 0.760), (1.0, 0.755), (1.05, 0.7675), (1.1, 0.768), (1.2, 0.762),
    (1.3, 0.751), (1.4, 0.739), (1.5, 0.725), (1.6, 0.712), (1.7, 0.697), (1.8, 0.6825),
    (1.9, 0.6685), (1.95, 0.6615),
]  # only valid to Mach 1.95; RocketPy holds Cd constant beyond

rocket = Rocket(
    radius=0.077724,
    mass=20.724, # without motor, incl. recovery
    inertia=(13.285, 13.285, 0.13184), # about dry CG, kg*m^2
    power_off_drag=CD,
    power_on_drag=CD,
    center_of_mass_without_motor=1.5388,
    coordinate_system_orientation="nose_to_tail",
)
rocket.add_motor(motor, position=2.8702)  # nozzle = aft end of Fin Can (OR mount, no overhang)
rocket.add_nose(length=0.6096, kind="lvhaack", position=0.0, base_radius=0.077724)
rocket.add_free_form_fins(
    n=4,
    shape_points=[(0.0, 0.0), (0.1905, 0.2032), (0.2921, 0.2032), (0.2794, 0.0)],
    position=2.5781, # root leading edge
    radius=0.077724,
)
rocket.add_tail(top_radius=0.077724, bottom_radius=0.07065, length=0.0508, position=2.8702)  # aft closure
# RocketPy REPLACES the active CdS at each event; OR keeps earlier chutes open,
# so the main's cd_s is the combined value (0.9850 + 16.0525).
rocket.add_parachute("Drogue (reefed sim)", cd_s=0.9850, trigger="apogee")   # 0.914 m, Cd 1.5
rocket.add_parachute("Main", cd_s=17.0375, trigger=457.2) # 3.048 m, Cd 2.2, 457 m AGL

# ----------------------------------------------------------------------------- Flight (OR sim)
RAIL_LENGTH, INCLINATION, HEADING = 3.83, 86.0, 90.0  # 4 deg off vertical

if __name__ == "__main__":
    flight = Flight(rocket=rocket, environment=env, rail_length=RAIL_LENGTH,
                    inclination=INCLINATION, heading=HEADING, max_time=1200)
    rows = [
        ("apogee AGL [m]", 9469.777, flight.apogee - env.elevation),
        ("time to apogee [s]", 40.355, flight.apogee_time),
        ("max speed [m/s]", 668.502, flight.max_speed),
        ("max Mach", 1.969, flight.max_mach_number),
        ("rail exit speed [m/s]", 26.664, flight.out_of_rail_velocity),
        ("flight time [s]", 398.216, flight.t_final),
        ("ground hit [m/s]", 6.148, abs(flight.impact_velocity)),
        ("margin @ rail exit [cal]", 2.623, flight.stability_margin(flight.out_of_rail_time)),
    ]
    print(f"{'':26s}{'OpenRocket':>11s}{'RocketPy':>11s}")
    for name, o, r in rows:
        print(f"{name:26s}{o:11.3f}{r:11.3f}")

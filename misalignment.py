"""
Manufacturing asymmetries for the SARP RocketPy Monte Carlos (shared by Sockeye and Steelhead).

Each Monte Carlo run draws a new set of build errors, the same three body-fixed perturbations that
C. P. Hoult's BENDIT7 carries ("Sounding Rocket Structural Design Loads", rev. 9, 2014, in the team
Drive next to BENDIT7.xls):

  1. Thrust misalignment angle  dT  [deg, 1 sigma PER PLANE, pitch and yaw drawn independently]
     Angle between the thrust vector and the body axis. RocketPy has no thrust-angle input, only a
     lateral OFFSET of the thrust line (Rocket.add_thrust_eccentricity), so the angle is converted to
     the offset that gives the same moment about the CG:
         e_T = L * sin(dT),    L = axial distance nozzle throat -> CG   (Hoult's L_T)
     What this leaves out: the side force T*sin(dT) itself (0.2% of T at 0.1 deg), and the change in
     L during the burn. RocketPy's eccentricity is one constant per flight, so L is taken at one time
     (LEVER_ARM_AT, default burnout = Hoult's loads condition). misalignment_check.py prints how much
     L changes over the burn.

  2. CG lateral offset  eps  [in, 1 sigma PER PLANE]
     CG off the geometric axis. Thrust (on the axis) then acts at -eps from the CG, and so does drag.
     Both are set directly, the same way Rocket.add_cm_eccentricity does it:
         thrust line offset = e_T - eps,     cp offset = -eps
     add_cm_eccentricity itself is NOT used: it overwrites the thrust offset from item 1.

  3. Fin cant error  dF_i  [deg, 1 sigma PER PANEL, every panel independent]
     The fin SET in sockeye.py / steelhead.py (FreeFormFins) is axisymmetric: one cant angle for all
     panels, which can only create roll. For the Monte Carlo the set is replaced by n separate
     FreeFormFin panels (RocketPy >= 1.11 individual-fin model), each with its own cant. Each panel's
     lift is rotated into the body frame and applied at its own, off-axis centre of pressure, so:
       - the panels' mean cant drives ROLL (as before),
       - differences between opposite panels give a net SIDE FORCE and a pitch/yaw moment,
         which the fin-set model cannot represent.
     Four individual panels reproduce the 4-fin set's normal-force slope exactly (RocketPy's
     fin_num_correction(4) = 4/2 = 2 effective panels); misalignment_check.py verifies this against
     the OpenRocket-matched models (static margin, apogee, AoA history) before trusting it.
     MEAN_FIN_CANT_DEG adds a deliberate cant (all panels, same roll sense) if the team sets one.

  4. Joint tilt  per airframe joint [deg, 1 sigma PER PLANE, every joint independent]
     Each coupler joint between the nose and the fin can tilts everything ahead of it. Only the nose
     cone generates lift ahead of the fins (RocketPy/Barrowman: no body-tube lift), so what matters
     is the nose's total tilt relative to the fin can = the vector SUM of all joint tilts. N joints
     of equal sigma give sqrt(N) x sigma. Modeled as a constant body-fixed force CNa_nose * tilt at
     the nose CP (see nose_tilt_surface). Per-joint sigmas only matter through that sum; the CG shift
     from tilting the forward mass is ~1% of the CG-offset sigma and is left out.

All distributions are zero-mean Gaussian, so the sign conventions above do not change any statistic.
They matter only for a deterministic check, and misalignment_check.py does that against hand calcs.

Inputs: misalignment.Spec, built from each vehicle's CONFIG block (US units: deg, in). Since
2026-11-29 the 1-sigma values are assumed 3-sigma tolerances divided by 3: CG offset 1 in, fin cant
1 deg, and thrust angle 0.25 deg from Knauber, "Thrust Misalignments of Fixed-Nozzle Solid Rocket
Motors" (JSR, 1996; professional solid motors). They are not measurements. Replace them with: fin cant
surveyed per panel at several span stations (Hoult's recommended practice), motor/nozzle alignment
(Knauber found case distortion under pressure was the largest source), and CG offset from a roller
balance. (Before 2026-11-29: the BENDIT7.xls inputs 0.002 rad, 0.015 ft, 0.004 rad.)

LIMITS
  * Rigid body, quasi-steady aero (RocketPy). No aeroelastic or fin-flutter effects.
  * Individual-fin aero is RocketPy's strip of Barrowman: no fin-fin interference beyond the
    lift-interference factor, no vortex shedding at high AoA.
  * AoA from these runs is a first-order loads input. Flight-critical structure still needs its own
    load cases, margins and review sign-off.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from rocketpy.rocket.aero_surface import FreeFormFin, FreeFormFins, NoseCone
from rocketpy.rocket.aero_surface.generic_surface import GenericSurface
from rocketpy.rocket.aero_surface.linear_generic_surface import LinearGenericSurface
from rocketpy.mathutils.vector_matrix import Vector
from rocketpy.stochastic import StochasticRocket

IN = 0.0254   # m per inch


@dataclass
class Spec:
    """1-sigma manufacturing errors. US units, like the rest of each vehicle's CONFIG."""
    sigma_thrust_angle_deg: float          # per plane
    sigma_cg_offset_in: float              # per plane
    sigma_fin_cant_deg: float              # per panel
    mean_fin_cant_deg: float = 0.0         # deliberate cant, all panels, same roll sense
    lever_arm_at: str | float = "burnout"  # "burnout" | "liftoff" | fixed nozzle->CG distance [ft]
    fin_phase_deg: float = 0.0             # angular position of panel 1 (others every 360/n)
    source: str = ""                       # where the sigmas came from, printed in the report
    # Airframe joints between the nose and the fin can: {joint name: 1-sigma tilt per plane [deg]}.
    # Each joint is drawn independently (pitch and yaw). Empty = no joint tilt.
    joint_tilt_sigma_deg: dict = field(default_factory=dict)

    def joint_total_sigma_deg(self):
        """1-sigma per plane of the nose's total tilt relative to the fin can (RSS over joints)."""
        return math.sqrt(sum(v ** 2 for v in self.joint_tilt_sigma_deg.values()))

    def describe(self):
        txt = (f"thrust {self.sigma_thrust_angle_deg:.3f} deg/plane, CG offset "
               f"{self.sigma_cg_offset_in:.3f} in/plane, fin cant {self.sigma_fin_cant_deg:.3f} deg/panel")
        if self.mean_fin_cant_deg:
            txt += f" about a {self.mean_fin_cant_deg:+.3f} deg mean"
        if self.joint_tilt_sigma_deg:
            txt += (f", joint tilt {len(self.joint_tilt_sigma_deg)} joints -> nose "
                    f"{self.joint_total_sigma_deg():.3f} deg/plane")
        return txt + " (1 sigma" + (f"; {self.source})" if self.source else ")")


def nozzle_to_cg(rocket, t):
    """Axial distance nozzle -> CG [m] at time t (rocket coordinates, either orientation)."""
    return abs(float(rocket.center_of_mass(t)) - float(rocket.nozzle_position))


def lever_arm_m(rocket, spec: Spec):
    """L used to turn the thrust angle into an offset [m], and {"liftoff": L0, "burnout": Lb} [m]."""
    l0 = nozzle_to_cg(rocket, 0.0)
    lb = nozzle_to_cg(rocket, rocket.motor.burn_out_time)
    at = spec.lever_arm_at
    L = lb if at == "burnout" else l0 if at == "liftoff" else float(at) * 0.3048
    return L, {"liftoff": l0, "burnout": lb}


def find_fin_set(rocket):
    """The rocket's (only) FreeFormFins set and its position [m, rocket axis]."""
    sets = [(s, p) for s, p in rocket.aerodynamic_surfaces if isinstance(s, FreeFormFins)]
    if len(sets) != 1:
        raise TypeError(f"expected exactly one FreeFormFins set, found {len(sets)}; "
                        "extend misalignment.individual_fins for other fin types")
    surf, pos = sets[0]
    return surf, float(pos.z)


def individual_fins(fin_set: FreeFormFins, cants_deg, phase_deg=0.0):
    """Split a FreeFormFins set into len(cants_deg) FreeFormFin panels with their own cant angles."""
    n = fin_set.n
    if len(cants_deg) != n:
        raise ValueError(f"{n} panels need {n} cant angles, got {len(cants_deg)}")
    return [FreeFormFin(angular_position=(phase_deg + k * 360.0 / n) % 360.0,
                        shape_points=fin_set.shape_points, rocket_radius=fin_set.rocket_radius,
                        cant_angle=float(c), airfoil=fin_set.airfoil, name=f"Fin {k + 1}")
            for k, c in enumerate(cants_deg)]


@dataclass
class Draw:
    """One run's build errors (SI internally) plus the US-unit record written to summary.csv."""
    thrust_angle_rad: np.ndarray = field(default_factory=lambda: np.zeros(2))   # (x, y)
    cg_offset_m: np.ndarray = field(default_factory=lambda: np.zeros(2))
    fin_cant_deg: np.ndarray = field(default_factory=lambda: np.zeros(4))
    joint_tilt_rad: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))   # (joint, x/y)

    def nose_tilt_rad(self):
        """Total tilt of the nose relative to the fin can (x, y): the sum over all joints."""
        jt = np.asarray(self.joint_tilt_rad, float).reshape(-1, 2)
        return jt.sum(axis=0) if len(jt) else np.zeros(2)

    def record(self, L, thrust_ecc, n):
        d = {"thrust_misalign_x_deg": math.degrees(self.thrust_angle_rad[0]),
             "thrust_misalign_y_deg": math.degrees(self.thrust_angle_rad[1]),
             "thrust_misalign_deg": math.degrees(float(np.hypot(*self.thrust_angle_rad))),
             "cg_offset_x_in": self.cg_offset_m[0] / IN, "cg_offset_y_in": self.cg_offset_m[1] / IN,
             "thrust_ecc_x_in": thrust_ecc[0] / IN, "thrust_ecc_y_in": thrust_ecc[1] / IN,
             "lever_arm_ft": L / 0.3048, "fin_cant_mean_deg": np.mean(self.fin_cant_deg)}
        d = {k: float(v) for k, v in d.items()}                      # plain floats for the JSON logs
        d.update({f"fin_cant_{k + 1}_deg": float(c) for k, c in enumerate(self.fin_cant_deg)})
        nt = np.degrees(self.nose_tilt_rad())
        d.update({"nose_tilt_x_deg": float(nt[0]), "nose_tilt_y_deg": float(nt[1]),
                  "nose_tilt_deg": float(np.hypot(*nt))})
        return d


def record_keys(n_fins):
    return (["thrust_misalign_x_deg", "thrust_misalign_y_deg", "thrust_misalign_deg", "cg_offset_x_in",
             "cg_offset_y_in", "thrust_ecc_x_in", "thrust_ecc_y_in", "lever_arm_ft", "fin_cant_mean_deg"]
            + [f"fin_cant_{k + 1}_deg" for k in range(n_fins)]
            + ["nose_tilt_x_deg", "nose_tilt_y_deg", "nose_tilt_deg"])


def fix_static_bookkeeping(rocket, n):
    """Re-evaluate the rocket's static CNa / CP / margins with each individual panel weighted
    fin_num_correction(n) / n (= 1/2 for 4 fins).

    Why: Rocket.evaluate_center_of_pressure just sums every surface's clalpha, so 4 separate panels
    count as 4 lifting fins, double the 4-fin set (only 2 panels lift in any one plane). That only
    affects the STATIC numbers (rocket.static_margin, stability_margin, cp_position, and
    flight.static_margin / stability_margin derived from them). The 6-DOF forces are computed per
    panel from its own local AoA and are unaffected.
    """
    w = FreeFormFins.fin_num_correction(n) / n
    rocket.total_lift_coeff_der.set_source(lambda mach: 0)
    rocket.cp_position.set_source(lambda mach: 0)
    for surf, pos in rocket.aerodynamic_surfaces:
        if isinstance(surf, GenericSurface) or not hasattr(surf, "clalpha"):
            continue
        k = (surf.rocket_radius / rocket.radius) ** 2 * (w if isinstance(surf, FreeFormFin) else 1.0)
        rocket.total_lift_coeff_der += k * surf.clalpha
        rocket.cp_position += k * surf.clalpha * (pos.z - rocket._csys * surf.cpz)
    rocket.cp_position /= rocket.total_lift_coeff_der
    rocket.evaluate_stability_margin()
    rocket.evaluate_static_margin()


def panels_match_set(fin_set, panels, mach=0.5, tol=0.01):
    """Sum of the uncanted panels' aero normal force vs the fin set's, for the same crossflow at
    1, 4 and 10 deg AoA and several roll orientations (cp on the axis for both). Raises if they
    differ by more than tol. Typical: 0 in the fin planes, <0.1% at 4 deg, ~0.5% at 10 deg off-plane
    (each panel takes atan of its own crossflow component; the set is linear in total AoA)."""
    from rocketpy.mathutils.vector_matrix import Vector
    cp = Vector([0.0, 0.0, 0.0])
    w0 = Vector([0.0, 0.0, 0.0])
    worst = 0.0
    for a_deg in (1.0, 4.0, 10.0):
        for psi in np.radians([0.0, 22.5, 45.0, 67.5, 130.0]):
            a = math.radians(a_deg)
            v = Vector([math.sin(a) * math.cos(psi), math.sin(a) * math.sin(psi), -math.cos(a)]) * 100.0
            ref = np.array(fin_set.compute_forces_and_moments(v, 100.0, mach, 1.0, cp, w0)[:2])
            tot = np.sum([p.compute_forces_and_moments(v, 100.0, mach, 1.0, cp, w0)[:2] for p in panels], axis=0)
            worst = max(worst, float(np.linalg.norm(tot - ref) / np.linalg.norm(ref)))
    if worst > tol:
        raise RuntimeError(f"individual fin panels do not reproduce the fin set's normal force "
                           f"(worst relative difference {worst:.2%})")
    return worst


def find_nose(rocket):
    """The rocket's nose cone and the axial position of its centre of pressure [m, rocket axis]."""
    noses = [(s, p) for s, p in rocket.aerodynamic_surfaces if isinstance(s, NoseCone)]
    if len(noses) != 1:
        raise TypeError(f"expected exactly one nose cone, found {len(noses)}")
    nose, pos = noses[0]
    return nose, float(pos.z - rocket._csys * nose.cpz)


class NoseTiltSurface(LinearGenericSurface):
    """Constant body-fixed normal force at the nose CP from the nose's tilt relative to the fin can.

    Subclasses LinearGenericSurface so RocketPy's Flight treats it as a generic surface and its static
    CP bookkeeping skips it, but computes the force directly: the stock generic surface evaluates all
    ~18 coefficient Functions every solver step, which made a Monte Carlo run ~2.5x slower.
    Force in body axes: (C_N * tilt_x, -C_N * tilt_y, 0) * q S with C_N = CNa_nose(M) (RocketPy's
    lift/side-force sign convention for cL_0 / cQ_0), moment = cp x force about the dry CG.
    """

    def __init__(self, rocket, tilt_rad, nose):
        super().__init__(reference_area=rocket.area, reference_length=2 * rocket.radius,
                         coefficients={}, name="Nose tilt (joints)")
        self._k = (nose.rocket_radius / rocket.radius) ** 2
        self._tx, self._ty = float(tilt_rad[0]), float(tilt_rad[1])
        self._cna = nose.clalpha

    def compute_forces_and_moments(self, stream_velocity, stream_speed, stream_mach, rho, cp,
                                   omega, reynolds=None, *args):
        qs_cn = 0.5 * rho * stream_speed ** 2 * self.reference_area * self._k * self._cna.get_value_opt(stream_mach)
        force = Vector([qs_cn * self._tx, -qs_cn * self._ty, 0.0])
        M1, M2, M3 = cp ^ force
        return force[0], force[1], force[2], M1, M2, M3


def nose_tilt_surface(rocket, tilt_rad):
    """NoseTiltSurface for a nose tilted (x, y) [rad] relative to the fin can, and where it goes.

    Joint tilt model: every airframe joint between the nose and the fin can is a small rotation of
    everything ahead of it. In RocketPy's (Barrowman) aerodynamics the body tube carries no normal
    force and the fins are aft of all joints, so the only surface that sees the tilt is the nose
    cone: it flies at alpha + (sum of joint tilts). Its extra normal force CNa_nose(M) * tilt,
    applied at the nose CP, is the Cm0_joint = CNa_nose * (x_cp_nose - x_cg)/d * delta_joint term in
    the team's resonance calculator. Left out: the CG shift from tilting the mass ahead of each
    joint (~0.004 in for Sockeye's nose joint at 0.08 deg, vs a 0.33 in CG-offset sigma) and any lift
    from the kinked body itself.
    """
    nose, x_cp = find_nose(rocket)
    return NoseTiltSurface(rocket, tilt_rad, nose), x_cp


def apply(rocket, fin_set, fin_position, spec: Spec, draw: Draw, L):
    """Add the drawn errors to a rocket that has NO fins yet (fins go on as individual panels)."""
    rocket.add_surfaces(individual_fins(fin_set, draw.fin_cant_deg, spec.fin_phase_deg),
                        [fin_position] * fin_set.n)
    e_T = L * np.sin(draw.thrust_angle_rad) - draw.cg_offset_m
    rocket.add_thrust_eccentricity(float(e_T[0]), float(e_T[1]))
    rocket.add_cp_eccentricity(float(-draw.cg_offset_m[0]), float(-draw.cg_offset_m[1]))
    nt = draw.nose_tilt_rad()
    if np.any(nt != 0):
        surf, x_cp = nose_tilt_surface(rocket, nt)
        rocket.add_surfaces(surf, x_cp)
    # last: every add_surfaces() re-runs RocketPy's own CP sum, which overwrites this correction
    fix_static_bookkeeping(rocket, fin_set.n)
    rocket.misalign_info = draw.record(L, e_T, fin_set.n)
    return rocket


class MisalignedRocket(StochasticRocket):
    """StochasticRocket that adds a fresh draw of build errors on every create_object().

    Build it WITHOUT the fin set (it is added here, split into panels). Everything else (motor,
    nose, tail, parachutes, eccentricity-free positions) goes through StochasticRocket as usual.
    Seed with reset_seed(); RocketPy's serial MonteCarlo does not reseed models itself.
    """

    def __init__(self, rocket, spec: Spec, fin_set, fin_position, seed=None, **kwargs):
        self.spec, self.fin_set, self.fin_position = spec, fin_set, fin_position
        # NB: no tuple/list attributes here: StochasticModel samples every tuple/list in __dict__
        self.L, self.L_range = lever_arm_m(rocket, spec)
        self.rng = np.random.default_rng(seed)
        self.panel_force_error = panels_match_set(fin_set, individual_fins(fin_set, [0.0] * fin_set.n,
                                                                          spec.fin_phase_deg))
        super().__init__(rocket, **kwargs)

    def _set_stochastic(self, seed=None):
        super()._set_stochastic(seed)
        if hasattr(self, "spec"):
            self.reset_seed(seed)     # parallel workers get distinct SeedSequences

    def reset_seed(self, seed=None):
        # Own stream, separate from the wind's: run k sees the same wind with or without
        # misalignment, so runs can be compared one-to-one against the wind-only results.
        if seed is None:
            ss = None
        elif isinstance(seed, np.random.SeedSequence):
            ss = np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, 7))
        else:
            ss = np.random.SeedSequence([int(seed), 7])
        self.rng = np.random.default_rng(ss)

    def draw(self):
        s, rng, n = self.spec, self.rng, self.fin_set.n
        d = Draw(thrust_angle_rad=np.radians(rng.normal(0.0, s.sigma_thrust_angle_deg, 2)),
                 cg_offset_m=rng.normal(0.0, s.sigma_cg_offset_in, 2) * IN,
                 fin_cant_deg=rng.normal(s.mean_fin_cant_deg, s.sigma_fin_cant_deg, n))
        # joints drawn last, so adding joints doesn't change the other draws for a given seed
        sig = np.array(list(s.joint_tilt_sigma_deg.values()), float)
        d.joint_tilt_rad = np.radians(rng.normal(0.0, 1.0, (len(sig), 2)) * sig[:, None]) if len(sig) else np.zeros((0, 2))
        return d

    def create_object(self, draw: Draw | None = None):
        rocket = super().create_object()
        d = self.draw() if draw is None else draw
        apply(rocket, self.fin_set, self.fin_position, self.spec, d, self.L)
        self.last_rnd_dict["misalignment"] = rocket.misalign_info    # logged to inputs.txt
        return rocket

    def create_bare(self):
        """The rocket with everything except the fins and the build errors (for checks)."""
        return super().create_object()

    def create_nominal(self):
        """Same rocket with zero build errors (individual panels, no cant): for the equivalence guard."""
        return self.create_object(Draw(fin_cant_deg=np.full(self.fin_set.n, self.spec.mean_fin_cant_deg)))


# ------------------------------------------------------------------ flight metrics
def roll_metrics(flight, rocket, burn_out_time):
    """Roll rate and Hoult's roll/pitch frequency ratio at burnout.

    `rocket` should be the NOMINAL (fin-set) rocket: its static CNa and margin feed w_n.

    ratio = |p| / w_n, w_n = sqrt(q S d CNa SM / I_yy) the undamped pitch natural frequency
    (Hoult's lambda_R / lambda_P, BENDIT7 Appendix E). Body-fixed errors are amplified roughly by
    1 / |1 - ratio^2|; Hoult advises keeping the ratio under ~0.3-0.4.
    """
    t = min(burn_out_time, flight.apogee_time if flight.apogee_time > 0 else burn_out_time)
    p = abs(float(flight.w3(t)))
    mach = float(flight.mach_number(t))
    q = float(flight.dynamic_pressure(t))
    sm = float(rocket.stability_margin(mach, t))                    # calibers
    cna = float(rocket.total_lift_coeff_der(mach))                  # 1/rad, on rocket.area
    i_yy = float(rocket.I_11(t))
    k = q * rocket.area * 2 * rocket.radius * cna * sm
    wn = math.sqrt(k / i_yy) if k > 0 else float("nan")
    t_r = flight.out_of_rail_time
    tt = np.asarray(flight.w3.x_array)
    asc = (tt >= t_r) & (tt <= (flight.apogee_time if flight.apogee_time > 0 else tt[-1]))
    p_max = float(np.max(np.abs(np.asarray(flight.w3.y_array)[asc]))) if asc.any() else p
    return {"roll_rate_burnout_hz": p / (2 * math.pi), "roll_rate_max_ascent_hz": p_max / (2 * math.pi),
            "pitch_freq_burnout_hz": wn / (2 * math.pi), "roll_pitch_ratio_burnout": p / wn}


ROLL_KEYS = ["roll_rate_burnout_hz", "roll_rate_max_ascent_hz", "pitch_freq_burnout_hz",
             "roll_pitch_ratio_burnout"]


def rayleigh(x):
    """Planar 1-sigma of a 2-D (pitch + yaw) quantity from samples of its magnitude.

    Total AoA = |(alpha_pitch, alpha_yaw)|. If each plane is zero-mean Gaussian with the same sigma,
    the magnitude is Rayleigh and sigma_planar = sqrt(mean(x^2) / 2) (maximum-likelihood fit).
    BENDIT7 takes this planar 1-sigma and applies its own Rayleigh step for the chosen probability.
    Only meaningful for the asymmetry-only case (calm air): wind adds a non-zero mean.
    """
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2) / 2))


def rayleigh_quantile(sigma, p):
    """Magnitude not exceeded with probability p, for a Rayleigh with planar sigma (Hoult eq. 15)."""
    return sigma * math.sqrt(-2 * math.log(1 - p))


# ------------------------------------------------------------------ report / plot (shared)
def has_misalignment(res):
    return "thrust_misalign_deg" in res


def fin_cant_difference(res):
    """|(dF_1 - dF_3, dF_2 - dF_4)| [deg] for 4 panels (pairs k, k + n/2 in general): the part of the
    fin errors that gives a net side force rather than roll."""
    keys = sorted(k for k in res if k.startswith("fin_cant_") and k.endswith("_deg") and k[9:-4].isdigit())
    n = len(keys)
    if n == 0 or n % 2:
        return np.full(len(next(iter(res.values()))), np.nan)
    c = np.array([res[f"fin_cant_{k + 1}_deg"] for k in range(n)])
    return np.sqrt(sum((c[k] - c[k + n // 2]) ** 2 for k in range(n // 2)))


def print_report(res, spec: Spec, L_range, still_air, pr=0.999):
    """Misalignment section of a vehicle's Monte Carlo report.

    still_air: True for a --calm --gusts none run. Then the AoA spread is from build errors alone and
    its planar 1-sigma is the number BENDIT7 wants (Hoult's RSS of thrust, CG and fin terms).
    """
    l0, lb = L_range["liftoff"], L_range["burnout"]
    print(f"\nbuild errors: {spec.describe()}")
    print(f"  thrust-angle lever arm (nozzle->CG): {lb / 0.3048:.2f} ft at burnout, {l0 / 0.3048:.2f} ft at "
          f"liftoff; using {spec.lever_arm_at}")
    p = np.percentile
    rr, ratio = res["roll_rate_burnout_hz"], res["roll_pitch_ratio_burnout"]
    print(f"  roll rate at burnout [Hz]: P50 {p(rr, 50):.2f}  P95 {p(rr, 95):.2f}  max {rr.max():.2f}  |  "
          f"pitch natural freq {np.nanmedian(res['pitch_freq_burnout_hz']):.2f} Hz")
    print(f"  roll/pitch ratio at burnout: P50 {p(ratio, 50):.2f}  P95 {p(ratio, 95):.2f}  max {ratio.max():.2f}"
          f"  ({np.mean(ratio > 0.3):.1%} of runs above 0.3, Hoult's guideline 0.3-0.4)")
    key = "aoa_env_burnout"
    if still_air:
        s = rayleigh(res[key])
        print(f"  STILL AIR, build errors only -> AoA envelope at burnout: planar 1-sigma {s:.3f} deg "
              f"({math.radians(s):.5f} rad), Rayleigh fit")
        print(f"    BENDIT7 input: '1 sigma alpha' = {math.radians(s):.5f} rad (zero BENDIT's own thrust/CG/fin "
              f"terms if you enter it as a total)")
        for pr_ in (0.99, pr):
            print(f"    Rayleigh AoA at Pr={pr_}: {rayleigh_quantile(s, pr_):.3f} deg   vs  Monte Carlo P{pr_ * 100:g}: "
                  f"{p(res[key], pr_ * 100):.3f} deg")
        print(f"    (Monte Carlo well above Rayleigh = heavy tail, usually roll resonance: use the Monte Carlo "
              f"percentile, with enough runs; P{pr * 100:g} needs >> {1 / (1 - pr):.0f})")
        for k_ in ("aoa_burnout", "aoa_at_max_q"):
            print(f"    planar 1-sigma {k_}: {rayleigh(res[k_]):.3f} deg")
    # what drives the AoA: rank correlation with each error
    from scipy.stats import spearmanr
    drivers = {"thrust angle |dT|": res["thrust_misalign_deg"],
               "thrust-line offset |e_T|": np.hypot(res["thrust_ecc_x_in"], res["thrust_ecc_y_in"]),
               "CG offset |eps|": np.hypot(res["cg_offset_x_in"], res["cg_offset_y_in"]),
               "mean fin cant |dF|": np.abs(res["fin_cant_mean_deg"]),
               "opposite-fin cant diff.": fin_cant_difference(res),
               **({"nose tilt from joints": res["nose_tilt_deg"]} if "nose_tilt_deg" in res else {}),
               "roll/pitch ratio": ratio}
    if "wind_ref_fps" in res and np.ptp(res["wind_ref_fps"]) > 0:
        drivers["mean wind"] = res["wind_ref_fps"]
    print(f"  Spearman rank correlation with {key} (and with max q*alpha):")
    for name, x in drivers.items():
        print(f"    {name:26s} {spearmanr(x, res[key])[0]:+.2f}   ({spearmanr(x, res['max_q_alpha_psideg'])[0]:+.2f})")


def plot(res, title=""):
    """AoA envelope at burnout vs thrust-line offset (coloured by roll/pitch ratio) + ratio histogram."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    e = np.hypot(res["thrust_ecc_x_in"], res["thrust_ecc_y_in"])
    sc = ax[0].scatter(e, res["aoa_env_burnout"], s=6, c=res["roll_pitch_ratio_burnout"], cmap="viridis")
    ax[0].set(xlabel="thrust-line offset from CG |e_T| [in]", ylabel="AoA envelope near burnout [deg]")
    fig.colorbar(sc, ax=ax[0], label="roll / pitch frequency ratio")
    ax[1].scatter(np.abs(res["fin_cant_mean_deg"]), res["roll_rate_burnout_hz"], s=6)
    ax[1].set(xlabel="|mean fin cant| [deg]", ylabel="roll rate at burnout [Hz]")
    ax[2].hist(res["roll_pitch_ratio_burnout"], bins=30, color="C0")
    ax[2].axvspan(0.3, 0.4, color="k", alpha=.1, label="Hoult guideline 0.3-0.4")
    ax[2].set(xlabel="roll / pitch frequency ratio at burnout", ylabel="number of runs")
    ax[2].legend()
    for a_ in ax[:2]:
        a_.grid(alpha=.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig

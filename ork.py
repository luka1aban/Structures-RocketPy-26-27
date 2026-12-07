# Vendored copy of LoadsSolver/sarp_loads/ork.py (SARP Structures/Code/LoadsSolver), copied 2026-12-06
# so this repo runs on its own. Used by Steelhead/ork_fit.py. If the LoadsSolver copy changes, copy it here again.
"""
Read an OpenRocket .ork file: component tree with absolute positions, a
component-level mass model, the motor mount, and the saved simulations.

Positions inside this module are metres from the nose tip (OpenRocket's frame).
The load cases work in inches from the base; see `Vehicle.to_base_in`.
"""
from __future__ import annotations

import fnmatch
import gzip
import io
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

IN = 0.0254
LBM = 0.45359237

BODY_TAGS = ("nosecone", "bodytube", "transition")
INTERNAL_TAGS = ("innertube", "tubecoupler", "bulkhead", "centeringring", "engineblock")
POINT_TAGS = ("masscomponent", "parachute", "shockcord", "streamer")
FIN_TAGS = ("trapezoidfinset", "ellipticalfinset", "freeformfinset")
OTHER_TAGS = ("railbutton", "launchlug")
UNSUPPORTED_TAGS = ("podset", "parallelstage", "tubefinset")


# --------------------------------------------------------------------------- #
@dataclass
class Part:
    """One OpenRocket component, flattened."""
    name: str
    tag: str
    path: list            # names from the top-level body component down to this part
    top: float            # m from nose tip
    length: float         # m
    mass: float           # kg (own mass only; children are separate Parts)
    cg: float             # m from nose tip
    overridden: bool = False
    note: str = ""


@dataclass
class Simulation:
    index: int
    name: str
    status: str
    configid: str
    conditions: dict
    data: dict            # column name -> np.ndarray
    events: dict          # event type -> list of times
    summary: dict

    def col(self, name):
        return self.data[name]

    def at(self, name, t):
        """Linear interpolation of a column at time t."""
        return float(np.interp(t, self.data["Time"], self.data[name]))


@dataclass
class Motor:
    mount: str
    designation: str
    manufacturer: str
    length: float          # m
    diameter: float        # m
    aft_tip: float         # m from nose tip (aft end of motor)
    fwd_tip: float         # m from nose tip


@dataclass
class Vehicle:
    name: str
    file: str
    length: float                      # m, sum of body components
    ref_radius: float                  # m
    parts: list = field(default_factory=list)
    bodies: list = field(default_factory=list)   # (name, tag, top, length, r_fore, r_aft)
    sims: list = field(default_factory=list)
    motor_mounts: dict = field(default_factory=dict)   # mount name -> {configid: (designation, manufacturer, length, diameter, overhang)}
    mount_geom: dict = field(default_factory=dict)     # mount name -> (top, length)
    warnings: list = field(default_factory=list)
    fins: list = field(default_factory=list)           # dicts with fin geometry

    # -- frames ------------------------------------------------------------
    def to_base_in(self, x_tip_m):
        return (self.length - x_tip_m) / IN

    @property
    def length_in(self):
        return self.length / IN

    def structure_mass(self):
        return sum(p.mass for p in self.parts)

    def structure_cg_tip(self):
        m = self.structure_mass()
        return sum(p.mass * p.cg for p in self.parts) / m if m else float("nan")

    # -- sims --------------------------------------------------------------
    def sim(self, sel=None):
        if sel is None:
            for s in self.sims:
                if s.data:
                    return s
            raise ValueError("No simulation with saved flight data. Re-run a sim in OpenRocket and save.")
        if isinstance(sel, int) or (isinstance(sel, str) and sel.isdigit()):
            return self.sims[int(sel)]
        for s in self.sims:
            if s.name == sel:
                return s
        for s in self.sims:
            if sel.lower() in s.name.lower():
                return s
        raise ValueError(f"Simulation '{sel}' not found. Have: {[s.name for s in self.sims]}")

    def motor(self, configid):
        for mount, cfgs in self.motor_mounts.items():
            if configid in cfgs:
                des, man, ln, dia, overhang = cfgs[configid]
                top, mlen = self.mount_geom[mount]
                aft = top + mlen + overhang
                return Motor(mount, des, man, ln, dia, aft, aft - ln)
        return None


# --------------------------------------------------------------------------- #
def _num(text):
    if text is None:
        return None
    t = text.strip()
    if t.startswith("auto"):
        t = t[4:].strip()
        if not t:
            return None
    try:
        return float(t)
    except ValueError:
        return None


def _f(e, tag, default=None):
    v = _num(e.findtext(tag))
    return default if v is None else v


def _load_root(path_or_bytes):
    raw = path_or_bytes
    if isinstance(path_or_bytes, (str, bytes)) and not isinstance(path_or_bytes, bytes):
        with open(path_or_bytes, "rb") as fh:
            raw = fh.read()
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = [n for n in z.namelist() if n.endswith(".ork")] or z.namelist()
            raw = z.read(name[0])
    elif raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return ET.fromstring(raw)


def _density(e):
    m = e.find("material")
    return float(m.get("density")) if m is not None and m.get("density") else 0.0


def _axial(e, parent_top, parent_len, own_len):
    """Top of a subcomponent from nose tip, per OpenRocket's axial offset methods."""
    ao = e.find("axialoffset")
    if ao is None:
        ao = e.find("position")
    method = ao.get("method", ao.get("type", "top")) if ao is not None else "top"
    v = float(ao.text) if ao is not None and ao.text else 0.0
    if method == "top":
        return parent_top + v
    if method == "bottom":
        return parent_top + parent_len - own_len + v
    if method == "middle":
        return parent_top + parent_len / 2 - own_len / 2 + v
    if method == "absolute":
        return v
    if method == "after":
        return parent_top + parent_len + v
    raise ValueError(f"axial offset method {method}")


# -- body shell shapes ------------------------------------------------------ #
def _shape_radius(shape, param, L, R0, R1):
    """r(x) for a nose cone or transition of length L from radius R0 (fore) to R1 (aft)."""
    shape = (shape or "conical").lower()
    def r(x):
        if L <= 0:
            return R1
        u = min(max(x / L, 0.0), 1.0)
        if shape == "conical":
            f = u
        elif shape == "ogive":
            # OpenRocket's ogive: parameter 1 = tangent ogive, 0 = cone (secant ogives between)
            k = param if param is not None else 1.0
            if k < 0.001:
                f = u
            else:
                ln, rad = 1.0, 1.0
                Rr = math.sqrt((ln ** 2 + rad ** 2) * (((2 - k) * ln) ** 2 + (k * rad) ** 2) / (4 * (k * rad) ** 2))
                Ll = ln / k
                y0 = math.sqrt(max(Rr ** 2 - Ll ** 2, 0.0))
                f = math.sqrt(max(Rr ** 2 - (Ll - u) ** 2, 0.0)) - y0
        elif shape == "ellipsoid":
            f = math.sqrt(max(0.0, 1 - (1 - u) ** 2))
        elif shape == "power":
            k = param if param is not None else 0.5
            f = u ** k if u > 0 else 0.0
        elif shape == "parabolic":
            k = param if param is not None else 1.0
            f = (2 * u - k * u * u) / (2 - k) if k != 2 else u * (2 - u)
        elif shape == "haack":
            C = param if param is not None else 0.0
            th = math.acos(1 - 2 * u)
            f = math.sqrt(max(th - math.sin(2 * th) / 2 + C * math.sin(th) ** 3, 0.0) / math.pi)
            f = f / math.sqrt((math.pi + C * 0.0) / math.pi)  # f(1) = 1 for any C
        else:
            f = u
        return R0 + (R1 - R0) * f
    return r


def _shell_mass_cg(rfun, L, t, rho, filled=False, n=600):
    """Mass and CG (from fore end) of a thin shell of revolution, or a thick-walled solid."""
    m = mx = 0.0
    xs = np.linspace(0, L, n + 1)
    rs = np.array([rfun(x) for x in xs])
    for i in range(n):
        x0, x1, r0, r1 = xs[i], xs[i + 1], rs[i], rs[i + 1]
        rm = (r0 + r1) / 2
        if filled or t >= rm:
            dm = math.pi * rm ** 2 * (x1 - x0) * rho
        else:
            ri = max(rm - t, 0.0)
            ds = math.hypot(x1 - x0, r1 - r0)
            # wall measured normal to surface for the shell; area of annulus for thick walls
            dm = (math.pi * (rm ** 2 - ri ** 2) * (x1 - x0) * rho) if t > 0.25 * rm else 2 * math.pi * (rm - t / 2) * t * ds * rho
        m += dm
        mx += dm * (x0 + x1) / 2
    return m, (mx / m if m else L / 2)


def _fin_points(e):
    tag = e.tag
    if tag == "freeformfinset":
        return [(float(p.get("x")), float(p.get("y"))) for p in e.find("finpoints")]
    if tag == "trapezoidfinset":
        cr, ct, h, sw = _f(e, "rootchord"), _f(e, "tipchord"), _f(e, "height"), _f(e, "sweeplength", 0.0)
        return [(0, 0), (sw, h), (sw + ct, h), (cr, 0)]
    if tag == "ellipticalfinset":
        cr, h = _f(e, "rootchord"), _f(e, "height")
        pts = [(cr / 2 - cr / 2 * math.cos(a), h * math.sin(a)) for a in np.linspace(0, math.pi, 41)]
        return pts
    raise ValueError(tag)


def _polygon_area_cx(pts):
    A = cx = 0.0
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        c = x0 * y1 - x1 * y0
        A += c
        cx += (x0 + x1) * c
    A /= 2
    return abs(A), (cx / (6 * A) if A else 0.0)


def _cluster_count(e):
    cfg = (e.findtext("clusterconfiguration") or "single").lower()
    m = re.search(r"(\d+)", cfg)
    return int(m.group(1)) if m else {"single": 1, "double": 2, "triangle": 3, "square": 4}.get(cfg, 1)


# --------------------------------------------------------------------------- #
def load(path, name_hint=None) -> Vehicle:
    root = _load_root(path)
    rk = root.find("rocket")
    veh = Vehicle(name=rk.findtext("name") or "rocket", file=name_hint or str(path), length=0.0, ref_radius=0.0)
    stages = rk.find("subcomponents").findall("stage")
    if len(stages) > 1:
        veh.warnings.append(f"{len(stages)} stages found; all are treated as one rigid body.")

    x = 0.0
    max_r = 0.0
    for stage in stages:
        for c in stage.find("subcomponents"):
            if c.tag not in BODY_TAGS:
                if c.tag in UNSUPPORTED_TAGS:
                    veh.warnings.append(f"'{c.findtext('name')}' ({c.tag}) is not supported and was skipped.")
                continue
            L = _f(c, "length", 0.0)
            name = c.findtext("name")
            rho = _density(c)
            t = _f(c, "thickness", 0.0)
            filled = (c.findtext("filled") or "false") == "true"
            if c.tag == "nosecone":
                R1 = _f(c, "aftradius") or max_r
                R0 = 0.0
                r = _shape_radius(c.findtext("shape"), _f(c, "shapeparameter"), L, 0.0, R1)
            elif c.tag == "transition":
                R0 = _f(c, "foreradius") or max_r
                R1 = _f(c, "aftradius") or R0
                r = _shape_radius(c.findtext("shape"), _f(c, "shapeparameter"), L, R0, R1)
            else:
                R0 = R1 = _f(c, "radius") or max_r
                r = lambda _x, R=R0: R
            max_r = max(max_r, R0, R1)
            m, cgl = _shell_mass_cg(r, L, t, rho, filled)
            veh.bodies.append((name, c.tag, x, L, R0, R1))
            inner_r = (R1 - t) if c.tag == "bodytube" else None
            _add_part(veh, c, name, [name], x, L, m, x + cgl, inner_r)
            mm = c.find("motormount")
            if mm is not None:
                veh.mount_geom[name] = (x, L)
                cfgs = {}
                overhang = _f(mm, "overhang", 0.0)
                for mo in mm.findall("motor"):
                    cfgs[mo.get("configid")] = (mo.findtext("designation"), mo.findtext("manufacturer"),
                                                _f(mo, "length", 0.0), _f(mo, "diameter", 0.0), overhang)
                veh.motor_mounts[name] = cfgs
            x += L
    veh.length = x
    veh.ref_radius = max_r
    veh.sims = _parse_sims(root)
    return veh


def _add_part(veh, e, name, path, top, length, computed_mass, computed_cg, inner_r):
    """Append e (and recurse into its children) with OR override handling."""
    om = _num(e.findtext("overridemass"))
    ocg = _num(e.findtext("overridecg"))
    osub = (e.findtext("overridesubcomponentsmass") or "false") == "true"
    mass = om if om is not None else computed_mass
    cg = top + ocg if ocg is not None else computed_cg
    start = len(veh.parts)
    veh.parts.append(Part(name, e.tag, path, top, length, mass, cg, overridden=om is not None))
    sub = e.find("subcomponents")
    if sub is not None:
        for s in sub:
            _walk(veh, s, top, length, path, inner_r)
    if osub and om is not None:
        # OR: override mass replaces the whole assembly; CG stays the assembly's computed CG
        grp = veh.parts[start:]
        tot = sum(p.mass for p in grp) or 1.0
        acg = sum(p.mass * p.cg for p in grp) / tot if tot else cg
        for p in grp:
            p.mass = 0.0
        veh.parts[start].mass = om
        veh.parts[start].cg = top + ocg if ocg is not None else acg
        veh.parts[start].note = "override incl. subcomponents"


def _walk(veh, e, ptop, plen, ppath, parent_inner_r):
    tag = e.tag
    name = e.findtext("name") or tag
    path = ppath + [name]
    rho = _density(e)
    inner_r = parent_inner_r
    if tag in UNSUPPORTED_TAGS:
        veh.warnings.append(f"'{name}' ({tag}) is not supported and was skipped.")
        return
    if tag in POINT_TAGS:
        L = _f(e, "packedlength", 0.0)
        top = _axial(e, ptop, plen, L)
        if tag == "parachute":
            d = _f(e, "diameter", 0.0)
            lm = e.find("linematerial")
            lrho = float(lm.get("density")) if lm is not None else 0.0
            m = math.pi * (d / 2) ** 2 * rho + _f(e, "linecount", 0) * _f(e, "linelength", 0.0) * lrho
        elif tag == "shockcord":
            m = _f(e, "cordlength", 0.0) * rho
        elif tag == "streamer":
            m = _f(e, "striplength", 0.0) * _f(e, "stripwidth", 0.0) * rho
        else:
            m = _f(e, "mass", 0.0)
        _add_part(veh, e, name, path, top, L, m, top + L / 2, inner_r)
    elif tag in INTERNAL_TAGS:
        L = _f(e, "length", 0.0)
        top = _axial(e, ptop, plen, L)
        ro = _f(e, "outerradius") or parent_inner_r or 0.0
        if tag in ("bulkhead",):
            ri = 0.0
        elif tag in ("centeringring", "engineblock"):
            ri = _f(e, "innerradius") or 0.0
        else:
            ri = max(ro - _f(e, "thickness", 0.0), 0.0)
        n = _cluster_count(e) if tag == "innertube" else int(_f(e, "instancecount", 1) or 1)
        m = n * math.pi * (ro ** 2 - ri ** 2) * L * rho
        if tag in ("tubecoupler", "innertube"):
            inner_r = ri
        _add_part(veh, e, name, path, top, L, m, top + L / 2, inner_r)
    elif tag in FIN_TAGS:
        pts = _fin_points(e)
        cr = max(p[0] for p in pts if abs(p[1]) < 1e-12) if tag != "ellipticalfinset" else _f(e, "rootchord")
        top = _axial(e, ptop, plen, cr)
        A, cx = _polygon_area_cx(pts)
        n = int(_f(e, "fincount", None) or _f(e, "instancecount", 1) or 1)
        t = _f(e, "thickness", 0.0)
        m = n * A * t * rho
        veh.fins.append(dict(name=name, root_le_tip=top, points=pts, count=n, thickness=t,
                             span=max(p[1] for p in pts), root_chord=cr, area_one=A))
        _add_part(veh, e, name, path, top, cr, m, top + cx, inner_r)
    elif tag in OTHER_TAGS:
        if tag == "launchlug":
            L = _f(e, "length", 0.0)
            ro = _f(e, "radius", 0.0)
            ri = max(ro - _f(e, "thickness", 0.0), 0.0)
            m = math.pi * (ro ** 2 - ri ** 2) * L * rho
        else:
            L = 0.0
            m = 0.0
        top = _axial(e, ptop, plen, L)
        _add_part(veh, e, name, path, top, L, m, top + L / 2, inner_r)
    else:
        veh.warnings.append(f"'{name}' ({tag}) not recognised; skipped.")


def _parse_sims(root):
    out = []
    sims = root.find("simulations")
    if sims is None:
        return out
    for i, s in enumerate(sims.findall("simulation")):
        cond = s.find("conditions")
        conds = {}
        if cond is not None:
            for c in cond:
                if c.text and c.text.strip():
                    conds[c.tag] = c.text.strip()
        fd = s.find("flightdata")
        data, events, summary = {}, {}, {}
        if fd is not None:
            summary = {k: _num(v) for k, v in fd.attrib.items()}
            br = fd.find("databranch")
            if br is not None:
                types = br.get("types").split(",")
                rows = [[float(v) if v not in ("NaN", "") else np.nan for v in dp.text.split(",")]
                        for dp in br.findall("datapoint")]
                arr = np.array(rows, dtype=float) if rows else np.zeros((0, len(types)))
                data = {k: arr[:, j] for j, k in enumerate(types)}
                for ev in br.findall("event"):
                    events.setdefault(ev.get("type"), []).append(float(ev.get("time")))
        out.append(Simulation(i, s.findtext("name"), s.get("status", ""), conds.get("configid", ""),
                              conds, data, events, summary))
    return out


# --------------------------------------------------------------------------- #
# Grouping parts into lumped masses
# --------------------------------------------------------------------------- #
def group_parts(veh: Vehicle, groups: dict | None):
    """
    groups: {group_name: [name patterns]}. A part takes the group of the nearest
    ancestor (or itself) whose name matches a pattern. Unmatched parts fall into a
    group named after their top-level body component.
    Returns {group: dict(mass_kg, cg_tip_m, parts=[names])}, unmatched list.
    """
    groups = groups or {}

    def match(name):
        for g, pats in groups.items():
            for p in pats:
                if fnmatch.fnmatchcase(name, p) or name == p:
                    return g
        return None

    out, unmatched = {}, []
    for p in veh.parts:
        g = None
        for nm in reversed(p.path):
            g = match(nm)
            if g:
                break
        if g is None:
            g = p.path[0]
            if groups:
                unmatched.append(p.name)
        d = out.setdefault(g, dict(mass=0.0, mx=0.0, parts=[]))
        d["mass"] += p.mass
        d["mx"] += p.mass * p.cg
        d["parts"].append(p.name)
    for g, d in out.items():
        d["cg"] = d["mx"] / d["mass"] if d["mass"] else float("nan")
    return out, unmatched

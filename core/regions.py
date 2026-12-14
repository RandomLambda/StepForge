"""Exact primitives from a tessellated CAD part.

A smooth patch (`fit.segment`) of a CAD mesh is often several faces at once: a
fillet is tangent to the planes it joins, so dihedral angles do not separate
them, and the patch as a whole fits no single primitive. `split_patch` takes
such a patch apart: it collects the coplanar facets into planar regions, grows
cylinders, cones, spheres and tori from rings of regions whose vertices lie on
one such surface, and hands back the curved parts and what is left between
them.

It relies on what a CAD tessellation guarantees: its vertices lie ON the
exact surface, so a fit through them is exact up to the mesh's float
rounding. The test is therefore a tight vertex tolerance (`tight_tolerance`),
not the export tolerance. A plane next to a fillet leaves that tolerance
within a fraction of a millimetre of the tangent line, so a plane is never
taken for part of the fillet; a noisy mesh (a scan) passes no tight test and
keeps the old path.

`polish` refines a fitted primitive by Gauss-Newton on the true distances
(the algebraic fits take the axis from the facet normals, which a zig-zag
tessellation tilts) and then snaps what is round: radii and cone angles to
the coarsest step that still fits within the tight tolerance (5.0 mm, not
4.9999987 mm), and directions within noise of a coordinate axis onto it.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from . import fit as _fit

# Snap steps for radii (mm), coarsest first; 0.005 covers 1/8", 0.025" etc.
RADIUS_STEPS = (1.0, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01, 0.005, 0.001)
# Snap steps for a cone's semi-angle (degrees)
ANGLE_STEPS_DEG = (5.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.01)
# A direction this close to a coordinate axis (radians) is that axis.
AXIS_SNAP_RAD = 1e-5

MIN_REGIONS = 3        # a curved primitive grows from at least this many regions
MAX_REGIONS = 6000     # larger patches are left to the freeform tier
MIN_POINTS = 8
# a triangle lower than this share of its longest edge counts as a sliver
SLIVER_HEIGHT = 0.1
# A surface takes back pieces of at most this many triangles that segmentation
# cut off. Fewer than `split_patch` works on, so no piece has curved faces of
# its own.
MAX_STRAGGLER = 4
# Three parallel lines always lie on one cylinder, three lines through one
# point on one cone: a cylinder or cone counts once the mesh puts points on
# at least four of its lines.
MIN_RULINGS = 4
# A facet of a mesh on a surface leans from the surface's normal at its
# centroid by a fraction of the angle the facet spans. A fit that holds the
# vertices but stands across the facets (a cylinder touching both edges of a
# flat strip) is no surface of that mesh.
FACET_ANGLE_DEG = _fit.FACET_ANGLE_DEG
# the regions next to a curved primitive must leave it by this many tight
# tolerances (see `split_patch`)
MARGIN = 20.0
# The centroid of a facet may lie this fraction of the tolerance off the
# surface it is assigned to. Facets of a mesh made for the tolerance sag by a
# tenth of it or less; a flat quad that a huge cylinder merely touches at its
# corners sags by nearly all of it (a 90 x 5 mm wall of a pocket after a
# Tessellated round trip: 2.9 of 3.15 mm), and the plane that holds it
# exactly is the better surface.
CENTROID_FRACTION = 0.3


def tight_tolerance(verts: np.ndarray, tolerance: float) -> float:
    """Vertex tolerance for exact fits: well above the float32 rounding of
    the coordinates (Blender stores them in metres as float32), far below
    any geometric difference worth keeping. Never above a twentieth of the
    export tolerance."""
    if len(verts) == 0:
        return 0.05 * tolerance
    mag = float(np.abs(verts).max())
    tight = max(20.0 * 6e-8 * mag, 1e-4)
    return min(tight, 0.05 * tolerance)


# ---------------------------------------------------------------------------
# Gauss-Newton refinement of the analytic fits (true distances)
# ---------------------------------------------------------------------------

def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def refine_cylinder(pts: np.ndarray, cyl, fix_dir: bool = False,
                    fix_radius: bool = False, iters: int = 25):
    """Least-squares cylinder through `pts` started at `cyl`. Returns a new
    CylinderFit (max_err the largest |distance|) or None if it diverged."""
    a = _unit(np.asarray(cyl.axis_dir, dtype=float))
    c = np.asarray(cyl.axis_point, dtype=float).copy()
    r = float(cyl.radius)
    scale = max(r, 1e-9)
    for _ in range(iters):
        e1, e2 = _fit._orthonormal_basis(a)
        d = pts - c
        h = d @ a
        q = d - h[:, None] * a
        rho = np.linalg.norm(q, axis=1)
        if np.any(rho < 1e-12):
            return None
        u = q / rho[:, None]
        f = rho - r
        ue1, ue2 = u @ e1, u @ e2
        cols = []
        if not fix_dir:
            cols += [-h * ue1, -h * ue2]
        cols += [-ue1, -ue2]
        if not fix_radius:
            cols.append(-np.ones(len(pts)))
        J = np.stack(cols, axis=1)
        delta, *_ = np.linalg.lstsq(J, -f, rcond=None)
        k = 0
        if not fix_dir:
            a = _unit(a + delta[0] * e1 + delta[1] * e2)
            k = 2
        c = c + delta[k] * e1 + delta[k + 1] * e2
        if not fix_radius:
            r += float(delta[k + 2])
        if not np.all(np.isfinite(delta)) or r <= 0:
            return None
        if float(np.abs(delta).max()) < 1e-13 * scale:
            break
    c = c + float((pts.mean(axis=0) - c) @ a) * a
    d = pts - c
    rho = np.linalg.norm(d - np.outer(d @ a, a), axis=1)
    return _fit.CylinderFit(axis_point=c, axis_dir=a, radius=r,
                            max_err=float(np.abs(rho - r).max()))


def _cone_dist(pts, apex, a, th):
    d = pts - apex
    h = d @ a
    rho = np.linalg.norm(d - np.outer(h, a), axis=1)
    return rho * math.cos(th) - h * math.sin(th), d, h, rho


def refine_cone(pts: np.ndarray, cone, fix_dir: bool = False,
                fix_angle: bool = False, iters: int = 30, pointed: bool = False):
    """Least-squares cone (the nappe the axis opens into) started at `cone`.
    A point on the axis ends the search (None), unless `pointed`: the apex of
    a pointed cone is such a point."""
    a = _unit(np.asarray(cone.axis_dir, dtype=float))
    v = np.asarray(cone.apex, dtype=float).copy()
    th = float(cone.semi_angle)
    if float(((pts - v) @ a).mean()) < 0:
        a = -a
    scale = max(float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max()), 1e-9)
    for _ in range(iters):
        e1, e2 = _fit._orthonormal_basis(a)
        f, d, h, rho = _cone_dist(pts, v, a, th)
        if not pointed and np.any(rho < 1e-12):
            return None
        q = d - np.outer(h, a)
        # the apex has no direction around the axis
        u = np.where(rho[:, None] >= 1e-12, q / np.maximum(rho, 1e-12)[:, None], 0.0)
        ct, st = math.cos(th), math.sin(th)
        g = ct * u - st * a[None, :]
        cols = [-g[:, 0], -g[:, 1], -g[:, 2]]
        if not fix_dir:
            cols += [-ct * h * (u @ e1) - st * (d @ e1), -ct * h * (u @ e2) - st * (d @ e2)]
        if not fix_angle:
            cols.append(-rho * st - h * ct)
        J = np.stack(cols, axis=1)
        delta, *_ = np.linalg.lstsq(J, -f, rcond=None)
        if not np.all(np.isfinite(delta)):
            return None
        v = v + delta[:3]
        k = 3
        if not fix_dir:
            a = _unit(a + delta[3] * e1 + delta[4] * e2)
            k = 5
        if not fix_angle:
            th += float(delta[k])
        if not (0.0 < th < math.pi / 2):
            return None
        if float(np.abs(delta).max()) < 1e-13 * scale:
            break
    f, _, h, _ = _cone_dist(pts, v, a, th)
    if float(h.min()) <= (-1e-9 * scale if pointed else 0.0):     # the other nappe
        return None
    return _fit.ConeFit(apex=v, axis_dir=a, semi_angle=th, max_err=float(np.abs(f).max()))


def _torus_res(pts, c, a, big, small):
    d = pts - c
    w = d @ a
    q = d - w[:, None] * a
    rho = np.linalg.norm(q, axis=1)
    s = np.hypot(rho - big, w)
    return s - small, d, w, q, rho, s


def refine_torus(pts: np.ndarray, tor, fix_dir: bool = False, iters: int = 30):
    """Least-squares torus through `pts` started at `tor`: centre, axis and
    both radii (Gauss-Newton, a step taken only where it lowers the sum of
    squares). `fit._fit_torus_given_axis` takes the centre from an
    algebraic fit, which a part of a torus pulls off by a fraction of a
    millimetre. The torus stays a ring (`fit.ring_torus`). Returns a new
    TorusFit, or None if it went nowhere."""
    a = _unit(np.asarray(tor.axis_dir, dtype=float))
    c = np.asarray(tor.axis_point, dtype=float).copy()
    big, small = float(tor.major_radius), float(tor.minor_radius)
    if not _fit.ring_torus(big, small):
        return None
    scale = max(big + small, 1e-9)
    f, d, w, q, rho, s = _torus_res(pts, c, a, big, small)
    cost = float(f @ f)
    for _ in range(iters):
        if np.any(rho < 1e-12) or np.any(s < 1e-12):
            return None
        e1, e2 = _fit._orthonormal_basis(a)
        qh = q / rho[:, None]
        g = (rho - big) / s
        h = w / s
        # ds/dc = -(g qh + h a), ds/da = h d - g w qh, ds/dR = -g, df/dr = -1
        dc = -(g[:, None] * qh + h[:, None] * a[None, :])
        da = h[:, None] * d - (g * w)[:, None] * qh
        cols = [dc[:, 0], dc[:, 1], dc[:, 2]]
        if not fix_dir:
            cols += [da @ e1, da @ e2]
        cols += [-g, -np.ones(len(pts))]
        delta, *_ = np.linalg.lstsq(np.stack(cols, axis=1), -f, rcond=None)
        if not np.all(np.isfinite(delta)):
            return None
        step = 1.0
        while step > 1e-4:
            dl = step * delta
            c2 = c + dl[:3]
            a2, k = a, 3
            if not fix_dir:
                a2 = _unit(a + dl[3] * e1 + dl[4] * e2)
                k = 5
            big2, small2 = big + float(dl[k]), small + float(dl[k + 1])
            if _fit.ring_torus(big2, small2):
                res = _torus_res(pts, c2, a2, big2, small2)
                cost2 = float(res[0] @ res[0])
                if cost2 <= cost:
                    break
            step *= 0.5
        else:
            break
        c, a, big, small = c2, a2, big2, small2
        f, d, w, q, rho, s = res
        cost = cost2
        if float(np.abs(dl).max()) < 1e-13 * scale:
            break
    out = _fit.TorusFit(axis_point=c, axis_dir=a, major_radius=big, minor_radius=small)
    out.max_err = _torus_err(pts, out)
    return out


def _sphere_err(pts, c, r):
    return float(np.abs(np.linalg.norm(pts - c, axis=1) - r).max())


def _torus_err(pts, t):
    d = pts - t.axis_point
    w = d @ t.axis_dir
    rho = np.linalg.norm(d - np.outer(w, t.axis_dir), axis=1)
    return float(np.abs(np.hypot(rho - t.major_radius, w) - t.minor_radius).max())


# ---------------------------------------------------------------------------
# Snapping what is round
# ---------------------------------------------------------------------------

_AXES = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))


def snap_tolerance(pts: np.ndarray) -> float:
    """How far a value fitted through `pts` may be from a round one and still
    be taken for it: the float32 rounding of the coordinates (relative 6e-8,
    Blender's mesh) with a margin of four, not more. A derived dimension such
    as 39.57419701727 mm is not moved to 39.574 (2e-4 away), and a value
    that does land on a grid moves by far less than a micrometre."""
    mag = float(np.abs(pts).max()) if len(pts) else 1.0
    return max(2.4e-7 * mag, 1e-6)


def _snap_value(x: float, steps: Sequence[float], tol: float):
    """Values on the grid of each step (coarsest first) within `tol` of x."""
    out = []
    for s in steps:
        v = round(x / s) * s
        v = float(f"{v:.12g}")
        if abs(v - x) <= tol and v not in out:
            out.append(v)
    return out


def snap_direction(v: np.ndarray, tol_rad: float = AXIS_SNAP_RAD) -> np.ndarray | None:
    """`v` made exact where it is within `tol_rad` of something round: a
    coordinate axis (with v's sign), else a direction in a coordinate plane
    at a whole (or 0.5, 0.1 ...) degree angle. None if neither."""
    v = _unit(np.asarray(v, dtype=float))
    for ax in _AXES:
        c = float(v @ ax)
        if abs(c) >= math.cos(tol_rad):
            return ax * (1.0 if c > 0 else -1.0)
    for k in range(3):
        if abs(float(v[k])) > tol_rad:
            continue
        i, j = [m for m in range(3) if m != k]
        ang = math.degrees(math.atan2(float(v[j]), float(v[i])))
        for deg in _snap_value(ang, ANGLE_STEPS_DEG, math.degrees(tol_rad)):
            out = np.zeros(3)
            out[i] = math.cos(math.radians(deg))
            out[j] = math.sin(math.radians(deg))
            # exact zeros and ones where the angle is a multiple of 90
            out[np.abs(out) < 1e-15] = 0.0
            return out
    return None


def polish(fit_obj, pts: np.ndarray, tight: float, limit: float | None = None):
    """Refine `fit_obj` on `pts` and snap what is round within float noise
    (`snap_tolerance`): radii, cone angles, directions, plane offsets. Returns
    the polished fit, or `fit_obj` itself when nothing improves on it. The
    result never has a larger max_err than max(fit_obj.max_err, tight), nor
    than `limit`."""
    kind = getattr(fit_obj, "kind", None)
    base_err = float(getattr(fit_obj, "max_err", 0.0) or 0.0)
    bound = max(base_err, tight)
    if limit is not None:
        bound = min(bound, limit)
    snap = snap_tolerance(pts)
    size = float((pts.max(axis=0) - pts.min(axis=0)).max()) if len(pts) else 1.0
    ang_tol = max(snap / max(size, 1e-9), 1e-9)
    if kind == "plane":
        return _polish_plane(fit_obj, pts, bound, snap, ang_tol)
    if kind == "cylinder":
        best = refine_cylinder(pts, fit_obj)
        if best is None or best.max_err > bound:
            best = fit_obj
        return _snap_cylinder(best, pts, snap, ang_tol, bound)
    if kind == "cone":
        best = refine_cone(pts, fit_obj)
        if best is None or best.max_err > bound:
            best = fit_obj
        return _snap_cone(best, pts, snap, ang_tol, bound)
    if kind == "sphere":
        out = fit_obj
        for r in _snap_value(float(fit_obj.radius), RADIUS_STEPS, snap):
            # centre re-fitted for the fixed radius: a few GN steps
            c = np.asarray(fit_obj.center, dtype=float).copy()
            for _ in range(10):
                d = pts - c
                n = np.linalg.norm(d, axis=1)
                if np.any(n < 1e-12):
                    break
                J = -d / n[:, None]
                delta, *_ = np.linalg.lstsq(J, -(n - r), rcond=None)
                c = c + delta
            err = _sphere_err(pts, c, r)
            if err <= bound:
                out = _fit.SphereFit(center=c, radius=r, max_err=err)
                break
        return out
    if kind == "torus":
        out = fit_obj
        ref = refine_torus(pts, fit_obj)
        if ref is not None and ref.max_err <= bound and ref.max_err < base_err:
            out = ref
        # snaps keep what the refinement gained, up to float noise
        bound = min(bound, max(float(out.max_err), tight))
        d = snap_direction(out.axis_dir, max(ang_tol, AXIS_SNAP_RAD))
        if d is not None:
            t = refine_torus(pts, _fit.TorusFit(axis_point=out.axis_point, axis_dir=d,
                                                major_radius=out.major_radius,
                                                minor_radius=out.minor_radius),
                             fix_dir=True)
            if t is not None and t.max_err <= bound:
                out = t
        rr = _snap_value(float(out.major_radius), RADIUS_STEPS, snap)
        rm = _snap_value(float(out.minor_radius), RADIUS_STEPS, snap)
        if rr or rm:
            cand = _fit.TorusFit(axis_point=out.axis_point, axis_dir=out.axis_dir,
                                 major_radius=rr[0] if rr else out.major_radius,
                                 minor_radius=rm[0] if rm else out.minor_radius)
            cand.max_err = _torus_err(pts, cand)
            if cand.max_err <= bound and _fit.ring_torus(cand.major_radius, cand.minor_radius):
                out = cand
        return out
    return fit_obj


def _polish_plane(pf, pts, bound, snap, ang_tol):
    n = np.asarray(pf.normal, dtype=float)
    o = np.asarray(pf.origin, dtype=float)
    d = snap_direction(n, max(ang_tol, AXIS_SNAP_RAD))
    if d is not None:
        n = d
    # offset along the normal: the plane through the points' mean, then a
    # round offset (-12.0, not -12.000000104) if float noise is all it is
    off = float(np.mean(pts @ n))
    for v in _snap_value(off, RADIUS_STEPS, snap):
        if float(np.abs(pts @ n - v).max()) <= bound:
            off = v
            break
    origin = o - (float(o @ n) - off) * n
    err = float(np.abs(pts @ n - off).max())
    if err > bound:
        return pf
    return _fit.PlaneFit(origin=origin, normal=n, max_err=err)


def _snap_cylinder(cyl, pts, snap, ang_tol, bound):
    best = cyl
    fix_dir = False
    d = snap_direction(cyl.axis_dir, max(ang_tol, AXIS_SNAP_RAD))
    if d is not None:
        cand = refine_cylinder(pts, _fit.CylinderFit(axis_point=cyl.axis_point, axis_dir=d,
                                                     radius=cyl.radius), fix_dir=True)
        if cand is not None and cand.max_err <= bound:
            best, fix_dir = cand, True
    for r in _snap_value(float(best.radius), RADIUS_STEPS, snap):
        cand = refine_cylinder(pts, _fit.CylinderFit(axis_point=best.axis_point,
                                                     axis_dir=best.axis_dir, radius=r),
                               fix_dir=fix_dir, fix_radius=True)
        if cand is not None and cand.max_err <= bound:
            return cand
    return best


def _snap_cone(cone, pts, snap, ang_tol, bound):
    best = cone
    fix_dir = False
    d = snap_direction(cone.axis_dir, max(ang_tol, AXIS_SNAP_RAD))
    if d is not None:
        if float(d @ cone.axis_dir) < 0:
            d = -d
        cand = refine_cone(pts, _fit.ConeFit(apex=cone.apex, axis_dir=d,
                                             semi_angle=cone.semi_angle), fix_dir=True)
        if cand is not None and cand.max_err <= bound:
            best, fix_dir = cand, True
    # an angle change moves points far from the apex most: scale the
    # tolerance in degrees by the largest distance from the apex
    reach = float(np.linalg.norm(pts - best.apex, axis=1).max())
    tol_deg = math.degrees(snap / max(reach, 1e-9))
    for deg in _snap_value(math.degrees(best.semi_angle), ANGLE_STEPS_DEG, tol_deg):
        cand = refine_cone(pts, _fit.ConeFit(apex=best.apex, axis_dir=best.axis_dir,
                                             semi_angle=math.radians(deg)),
                           fix_dir=fix_dir, fix_angle=True)
        if cand is not None and cand.max_err <= bound:
            return cand
    return best


# ---------------------------------------------------------------------------
# Exact fit of a point set (tight tolerance)
# ---------------------------------------------------------------------------

_RANK = {"cylinder": 0, "cone": 1, "torus": 2, "sphere": 3}


def screen_fit(pts: np.ndarray, normals: np.ndarray, tight: float):
    """The plain algebraic fits (axis from the facet normals) that come close
    enough for `exact_fit` to have a chance: `(rank, error, kinds)` with the
    rank of the most common kind among them (cylinder, cone, torus, sphere)
    and its error, or None (also for a planar point set)."""
    if len(pts) < MIN_POINTS - 2 or len(normals) < 3:
        return None
    if _fit._fit_plane(pts).max_err <= tight:
        return None
    loose = 200.0 * tight
    axes = _fit._axis_candidates(normals)
    errs = {"cylinder": min(_fit._fit_cylinder_given_axis(pts, ax).max_err for ax in axes),
            "cone": min(_fit._fit_cone_given_axis(pts, ax).max_err for ax in axes),
            "torus": min(_fit._fit_torus_given_axis(pts, ax).max_err for ax in axes),
            "sphere": _fit._fit_sphere(pts).max_err}
    kinds = tuple(k for k in ("cylinder", "cone", "torus", "sphere") if errs[k] <= loose)
    if not kinds:
        return None
    return _RANK[kinds[0]], errs[kinds[0]], kinds


def exact_fit(pts: np.ndarray, normals: np.ndarray, tight: float,
              kinds=("cylinder", "cone", "torus", "sphere")):
    """The curved primitive through `pts` within `tight`, tried in the order
    cylinder, cone, torus, sphere (points on two coaxial circles fit every
    one of them; a cylinder or cone is the common case in a machined part),
    or None. Planar point sets return None. `kinds` limits the kinds tried
    (`screen_fit`)."""
    if len(pts) < MIN_POINTS - 2 or len(normals) < 3:
        return None
    plane = _fit._fit_plane(pts)
    if plane.max_err <= tight:
        return None
    axes = _fit._axis_candidates(normals)
    loose = 200.0 * tight
    if "cylinder" in kinds:
        cyls = [_fit._fit_cylinder_given_axis(pts, ax) for ax in axes]
        # `axes[0]` is the direction the facet normals are most nearly
        # perpendicular to, as they are to a cylinder's axis, so it is tried
        # first. Points on two circles can lie on a second cylinder across
        # that direction (a short extruded arc also fits one of half the
        # extrusion depth), and the smaller error between two exact fits is
        # rounding noise.
        best = min(cyls, key=lambda c: c.max_err)
        for cyl in (cyls[0], best) if best is not cyls[0] else (best,):
            if cyl.max_err <= loose and cyl.radius > 0:
                ref = refine_cylinder(pts, cyl)
                if ref is not None and ref.max_err <= tight:
                    return ref
    if "cone" in kinds:
        cone = min((_fit._fit_cone_given_axis(pts, ax) for ax in axes),
                   key=lambda c: c.max_err)
        if cone.max_err <= loose:
            ref = refine_cone(pts, cone)
            if ref is not None and ref.max_err <= tight and \
                    math.degrees(ref.semi_angle) < 89.0:
                return ref
    if "torus" in kinds:
        # the torus refinement is costly: only for an axis whose plain fit is close
        for ax in axes:
            if _fit._fit_torus_given_axis(pts, ax).max_err > loose:
                continue
            tor = _fit._fit_torus_refined(pts, ax)
            if tor.max_err > tight:
                tor = refine_torus(pts, tor) or tor
            if tor.max_err <= tight and _fit.ring_torus(tor.major_radius, tor.minor_radius):
                return tor
    if "sphere" in kinds:
        sph = _fit._fit_sphere(pts)
        if sph.radius > 0 and sph.max_err <= tight:
            return sph
    return None


def _with_err(fit_obj, pts: np.ndarray):
    """A copy of `fit_obj` with `max_err` measured on `pts`."""
    out = type(fit_obj)(**{k: v for k, v in vars(fit_obj).items() if k != "max_err"})
    out.max_err = float(surface_distance(fit_obj, pts).max())
    return out


def refit_same(fit_obj, pts: np.ndarray):
    """`fit_obj`'s kind re-fitted on `pts`, started from `fit_obj`."""
    k = fit_obj.kind
    if k == "cylinder":
        return refine_cylinder(pts, fit_obj)
    if k == "cone":
        return refine_cone(pts, fit_obj)
    if k == "sphere":
        return _fit._fit_sphere(pts)
    if k == "torus":
        old = _fit._fit_torus_refined(pts, fit_obj.axis_dir)
        ref = refine_torus(pts, fit_obj)
        return ref if ref is not None and ref.max_err < old.max_err else old
    return None


def rulings(fit_obj, pts: np.ndarray, tight: float) -> int | None:
    """How many distinct lines of a cylinder or cone (`tight` apart or
    more, around the axis) the points lie on; None for other kinds."""
    if fit_obj.kind == "cylinder":
        a, o = fit_obj.axis_dir, fit_obj.axis_point
    elif fit_obj.kind == "cone":
        a, o = fit_obj.axis_dir, fit_obj.apex
    else:
        return None
    d = pts - o
    radial = d - np.outer(d @ a, a)
    r = np.linalg.norm(radial, axis=1)
    keep = r > 10.0 * tight             # a cone's apex is on every line
    if not np.any(keep):
        return 0
    e1, e2 = _fit._orthonormal_basis(a)
    th = np.arctan2(radial[keep] @ e2, radial[keep] @ e1)
    r = r[keep]
    order = np.argsort(th)
    th, r = th[order], r[order]
    gaps = np.diff(np.append(th, th[0] + 2.0 * np.pi))
    arc = gaps * np.minimum(r, np.roll(r, -1))
    return max(1, int(np.count_nonzero(arc > 10.0 * tight)))


def surface_normal(fit_obj, pts: np.ndarray) -> np.ndarray:
    """Unit normals of the surface at (or nearest to) `pts`, sign arbitrary."""
    k = fit_obj.kind
    if k == "plane":
        return np.tile(fit_obj.normal, (len(pts), 1))
    if k == "sphere":
        n = pts - fit_obj.center
    elif k in ("cylinder", "cone", "torus"):
        a = fit_obj.axis_dir
        o = fit_obj.apex if k == "cone" else fit_obj.axis_point
        d = pts - o
        w = d @ a
        radial = d - np.outer(w, a)
        rho = np.maximum(np.linalg.norm(radial, axis=1), 1e-300)
        rhat = radial / rho[:, None]
        if k == "cylinder":
            n = rhat
        elif k == "cone":
            n = math.cos(fit_obj.semi_angle) * rhat - math.sin(fit_obj.semi_angle) * a
        else:
            n = (rho - fit_obj.major_radius)[:, None] * rhat + np.outer(w, a)
    else:
        raise ValueError(k)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]


def facets_agree(fit_obj, verts: np.ndarray, faces, group) -> bool:
    """Whether every triangle of `group` faces the way `fit_obj` does at its
    centroid, within `FACET_ANGLE_DEG` either way. Within the export
    tolerance a surface can lie across its triangles (the wall of a hole in
    a plate fits the plate's mid-plane to half its thickness), which no
    triangulation of it would do."""
    tris = np.asarray([faces[t] for t in group], dtype=np.int64)
    if len(tris) == 0 or fit_obj.kind not in ("plane", "sphere", "cylinder", "cone", "torus"):
        return True
    P = verts[tris]
    cr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area2 = np.linalg.norm(cr, axis=1)
    good = area2 > 1e-12 * float(area2.max())
    if not good.any():
        return True
    sn = surface_normal(fit_obj, P[good].mean(axis=1))
    cos = np.abs(np.einsum("ij,ij->i", sn, cr[good] / area2[good][:, None]))
    return float(cos.min()) >= math.cos(math.radians(FACET_ANGLE_DEG))


def surface_distance(fit_obj, pts: np.ndarray) -> np.ndarray:
    k = fit_obj.kind
    if k == "cylinder":
        d = pts - fit_obj.axis_point
        rho = np.linalg.norm(d - np.outer(d @ fit_obj.axis_dir, fit_obj.axis_dir), axis=1)
        return np.abs(rho - fit_obj.radius)
    if k == "cone":
        f, _, _, _ = _cone_dist(pts, fit_obj.apex, fit_obj.axis_dir, fit_obj.semi_angle)
        return np.abs(f)
    if k == "sphere":
        return np.abs(np.linalg.norm(pts - fit_obj.center, axis=1) - fit_obj.radius)
    if k == "torus":
        d = pts - fit_obj.axis_point
        w = d @ fit_obj.axis_dir
        rho = np.linalg.norm(d - np.outer(w, fit_obj.axis_dir), axis=1)
        return np.abs(np.hypot(rho - fit_obj.major_radius, w) - fit_obj.minor_radius)
    if k == "plane":
        return np.abs((pts - fit_obj.origin) @ fit_obj.normal)
    raise ValueError(k)


# ---------------------------------------------------------------------------
# A B-rep vertex on the exact intersection of its faces
# ---------------------------------------------------------------------------

def _residual(fit_obj, x):
    """Signed distance of x from the surface and its gradient."""
    k = fit_obj.kind
    if k == "plane":
        n = fit_obj.normal
        return float((x - fit_obj.origin) @ n), n
    if k == "sphere":
        d = x - fit_obj.center
        ln = float(np.linalg.norm(d))
        return ln - fit_obj.radius, d / ln
    a = fit_obj.axis_dir
    o = fit_obj.apex if k == "cone" else fit_obj.axis_point
    d = x - o
    h = float(d @ a)
    q = d - h * a
    rho = float(np.linalg.norm(q))
    u = q / rho
    if k == "cylinder":
        return rho - fit_obj.radius, u
    if k == "cone":
        ct, st = math.cos(fit_obj.semi_angle), math.sin(fit_obj.semi_angle)
        return rho * ct - h * st, ct * u - st * a
    if k == "torus":
        dr = rho - fit_obj.major_radius
        ln = math.hypot(dr, h)
        return ln - fit_obj.minor_radius, (dr * u + h * a) / ln
    raise ValueError(k)


def _contact_line(plane, other, tight):
    """For a plane tangent to a cylinder along a line (a fillet meeting the
    face it blends into), the linear constraint that pins a point to that
    line across it: `(m, c)` with m.x = c. The two surfaces alone cannot do
    that, their distance grows only quadratically off the contact line."""
    if other.kind != "cylinder":
        return None
    n = plane.normal
    a = other.axis_dir
    if abs(float(n @ a)) > 1e-9:
        return None
    dist = float((other.axis_point - plane.origin) @ n)
    if abs(abs(dist) - other.radius) > tight:
        return None
    foot = other.axis_point - dist * n
    m = np.cross(n, a)
    m = m / float(np.linalg.norm(m))
    return m, float(m @ foot)


def align_tangent(cyl, planes, pts: np.ndarray, tight: float):
    """`cyl` moved (axis kept, radius kept) so that it touches exactly the
    planes in `planes` it already touches within `tight`: a fillet sits at
    radius distance from the faces it blends, which the fit through float
    rounded vertices only gets within noise. The smallest such move; None
    when there is no tangent plane or the moved cylinder leaves `pts` by more
    than `tight`."""
    a = cyl.axis_dir
    c = np.asarray(cyl.axis_point, dtype=float)
    rows, rhs = [], []
    for p in planes:
        n = p.normal
        if abs(float(n @ a)) > 1e-12:
            continue
        dist = float((c - p.origin) @ n)
        if abs(abs(dist) - cyl.radius) > tight:
            continue
        rows.append(n)
        rhs.append(float(p.origin @ n) + math.copysign(cyl.radius, dist))
    if not rows:
        return None
    rows.append(a)
    rhs.append(float(a @ c))
    A = np.array(rows)
    delta = np.linalg.pinv(A, rcond=1e-9) @ (np.array(rhs) - A @ c)
    moved = _fit.CylinderFit(axis_point=c + delta, axis_dir=a, radius=cyl.radius)
    moved.max_err = float(surface_distance(moved, pts).max())
    return moved if moved.max_err <= tight else None


def snap_point(p: np.ndarray, fits, max_move: float, tight: float):
    """`p` moved onto the intersection of every surface in `fits` (exact
    analytic fits that all pass within `tight` of it), by the smallest move;
    None if that needs more than `max_move` or does not converge."""
    fits = [f for f in fits if getattr(f, "kind", None) in
            ("plane", "cylinder", "cone", "sphere", "torus")]
    if len(fits) < 2:
        return None
    lin = []
    for f in fits:
        if f.kind != "plane":
            continue
        for g in fits:
            if g is not f:
                cl = _contact_line(f, g, tight)
                if cl is not None:
                    lin.append(cl)
    x = np.asarray(p, dtype=float).copy()
    scale = max(1.0, float(np.abs(x).max()))
    for _ in range(30):
        F, G = [], []
        try:
            for f in fits:
                r, g = _residual(f, x)
                F.append(r)
                G.append(g)
        except (ZeroDivisionError, FloatingPointError, ValueError):
            return None
        for m, c in lin:
            F.append(float(m @ x) - c)
            G.append(m)
        F = np.array(F)
        G = np.array(G)
        if not np.all(np.isfinite(F)) or not np.all(np.isfinite(G)):
            return None
        step = -np.linalg.pinv(G, rcond=1e-6) @ F
        x = x + step
        if float(np.abs(step).max()) <= 1e-15 * scale:
            break
    if float(np.linalg.norm(x - p)) > max_move:
        return None
    for f in fits:
        r, _ = _residual(f, x)
        # an inconsistent set (surfaces that do not quite meet here) or a
        # tangency the contact lines do not cover: keep the point
        if abs(r) > max(1e-9 * scale, 0.01 * tight):
            return None
    # rounding dust: -1.8E-16 where the intersection is at 0
    x[np.abs(x) < 1e-12 * scale] = 0.0
    return x


# ---------------------------------------------------------------------------
# Splitting a smooth patch
# ---------------------------------------------------------------------------

def _planar_regions(P: np.ndarray, normals: np.ndarray, area2: np.ndarray,
                    adj: list[list[int]], tight: float) -> list[int]:
    """Region id per triangle: coplanar facets (every vertex within `tight`
    of the seed triangle's plane) grown from the largest triangle down."""
    n = len(P)
    region = [-1] * n
    rid = 0
    for s in np.argsort(-area2, kind="stable").tolist():
        if region[s] >= 0:
            continue
        region[s] = rid
        n0 = normals[s]
        o0 = P[s].mean(axis=0)
        stack = [s]
        while stack:
            t = stack.pop()
            for nb in adj[t]:
                if region[nb] < 0 and float(np.abs((P[nb] - o0) @ n0).max()) <= tight:
                    region[nb] = rid
                    stack.append(nb)
        rid += 1
    return region


class Stragglers:
    """Facets of an exact curved surface that the segmentation left outside its
    patch: a fold a degree over the smooth angle, or a sliver. `patches` is the
    segmentation; `taken` holds the triangles handed to a surface."""

    def __init__(self, verts: np.ndarray, faces, patches):
        self.verts, self.faces, self.patches = verts, faces, patches
        self.taken: set[int] = set()
        self._across = None

    def _index(self):
        edge_tris: dict[tuple[int, int], list[int]] = {}
        for t, (a, b, c) in enumerate(self.faces):
            for u, v in ((a, b), (b, c), (c, a)):
                edge_tris.setdefault((u, v) if u < v else (v, u), []).append(t)
        self._across = [[] for _ in range(len(self.faces))]
        for ts in edge_tris.values():
            if len(ts) == 2:
                self._across[ts[0]].append(ts[1])
                self._across[ts[1]].append(ts[0])
        self._piece = {t: k for k, patch in enumerate(self.patches) for t in patch}

    def _corners(self, tris) -> np.ndarray:
        return self.verts[np.asarray([self.faces[t] for t in tris], dtype=np.int64)]

    def _facing(self, fit_obj, tris):
        """Per triangle: whether it faces with the surface, and is a sliver."""
        P = self._corners(tris)
        cr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        area2 = np.linalg.norm(cr, axis=1)
        sn = surface_normal(fit_obj, P.mean(axis=1))
        cos = np.abs(np.einsum("ij,ij->i", sn, cr)) / np.maximum(area2, 1e-300)
        longest = np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2).max(axis=1)
        return (cos >= math.cos(math.radians(FACET_ANGLE_DEG)),
                area2 < SLIVER_HEIGHT * longest ** 2)

    def _lies_on(self, fit_obj, piece, have, reach, tight) -> bool:
        P = self._corners(piece)
        if float(surface_distance(fit_obj, P.reshape(-1, 3)).max()) > tight or \
                float(surface_distance(fit_obj, P.mean(axis=1)).max()) > reach + tight:
            return False
        for t, faces_it, thin in zip(piece, *self._facing(fit_obj, piece)):
            if faces_it:
                continue
            around = self._across[t]
            if not (thin and len(around) == 3
                    and all(u in have or u in piece for u in around)
                    and self._facing(fit_obj, around)[0].all()):
                return False
        return True

    def of(self, fit_obj, group, tight: float) -> list:
        """The triangles of the pieces of at most `MAX_STRAGGLER` next to
        `group` that lie on `fit_obj`: vertices within `tight`, no facet
        farther from the surface than the group's own, and facing with it.
        The flat of a D-shaft has its corners on the cylinder too, but sags
        far more from it than the facets of the round do."""
        if fit_obj.kind not in ("cylinder", "cone", "torus", "sphere"):
            return []
        if self._across is None:
            self._index()
        have = set(group)
        reach = float(surface_distance(fit_obj, self._corners(group).mean(axis=1)).max())
        extra: list[int] = []
        front = list(group)
        while front:
            near = sorted({self._piece[u] for t in front for u in self._across[t]
                           if u not in have and u in self._piece})
            front = []
            for k in near:
                piece = self.patches[k]
                if len(piece) > MAX_STRAGGLER or self.taken.intersection(piece) \
                        or not self._lies_on(fit_obj, piece, have, reach, tight):
                    continue
                have.update(piece)
                extra.extend(piece)
                front.extend(piece)
        return extra


def split_patch(verts: np.ndarray, faces, patch: Sequence[int], tolerance: float,
                tight: float):
    """Curved primitives inside a smooth patch that fits no single primitive.

    Returns `(curved, rest)`: `curved` a list of `(fit, triangle_ids)`, every
    triangle's vertices within `tight` of the fit and its centroid within
    `tolerance`; `rest` the remaining triangles as connected components (lists
    of triangle ids). `curved` is empty when nothing was found."""
    patch = list(patch)
    n = len(patch)
    if n < 2 * MIN_REGIONS:
        return [], [patch]
    tris = np.asarray([faces[t] for t in patch], dtype=np.int64)
    P = verts[tris]
    cr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area2 = np.linalg.norm(cr, axis=1)
    normals = cr / np.maximum(area2, 1e-300)[:, None]
    edge_tris: dict[tuple[int, int], list[int]] = {}
    for i, (a, b, c) in enumerate(tris.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_tris.setdefault((u, v) if u < v else (v, u), []).append(i)
    adj: list[list[int]] = [[] for _ in range(n)]
    for ts in edge_tris.values():
        if len(ts) == 2:
            adj[ts[0]].append(ts[1])
            adj[ts[1]].append(ts[0])

    region = _planar_regions(P, normals, area2, adj, tight)
    n_reg = max(region) + 1
    if n_reg < MIN_REGIONS or n_reg > MAX_REGIONS:
        return [], [patch]
    members: list[list[int]] = [[] for _ in range(n_reg)]
    for i, r in enumerate(region):
        members[r].append(i)
    rnb: list[set[int]] = [set() for _ in range(n_reg)]
    for i in range(n):
        for j in adj[i]:
            if region[i] != region[j]:
                rnb[region[i]].add(region[j])
    good = area2 > 1e-12 * float(area2.max())

    # per region: its vertex ids and the centroids of its triangles
    reg_vids = [np.unique(tris[m].ravel()) for m in members]
    reg_cent = [P[m].mean(axis=1) for m in members]

    def vids_of(regs):
        return np.unique(np.concatenate([reg_vids[r] for r in regs]))

    def pts_of(regs):
        return verts[vids_of(regs)]

    def normals_of(regs):
        return np.array([normals[i] for r in regs for i in members[r] if good[i]])

    def centroid_ok(fit_obj, regs):
        c = np.concatenate([reg_cent[r] for r in regs])
        return float(surface_distance(fit_obj, c).max()) <= CENTROID_FRACTION * tolerance

    cos_facet = math.cos(math.radians(FACET_ANGLE_DEG))
    longest = np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2).max(axis=1)
    sliver = area2 < SLIVER_HEIGHT * longest ** 2

    def facets_agree(fit_obj, regs):
        idx = np.array([i for r in regs for i in members[r] if good[i]], dtype=np.int64)
        if not len(idx):
            return False
        sn = surface_normal(fit_obj, P[idx].mean(axis=1))
        on = np.abs(np.einsum("ij,ij->i", sn, normals[idx])) >= cos_facet
        if on.all():
            return True
        # The normal of a sliver says little about the surface it lies on, and
        # one sliver lost a whole 1 m quarter round. A sliver that faces
        # otherwise still counts if the triangles across all three of its edges
        # face with the surface. (Along an end cap, cap is on the other side.)
        agreeing = set(idx[on].tolist())
        return all(sliver[i] and len(adj[i]) == 3 and agreeing.issuperset(adj[i])
                   for i in idx[~on].tolist())

    def clear_margin(fit_obj, grown):
        # A face of a CAD part ends where another surface begins: the
        # neighbouring regions leave it by far more than float noise (a plane
        # next to a fillet, by its width squared over twice the radius). A
        # local fit on a freeform surface has neighbours that almost fit.
        on = vids_of(sorted(grown))
        for x in sorted({y for g in grown for y in rnb[g]} - grown):
            if owner[x] >= 0:
                continue
            ids = np.setdiff1d(reg_vids[x], on, assume_unique=True)
            if len(ids) and float(surface_distance(fit_obj, verts[ids]).max()) < MARGIN * tight:
                return False
        return True

    def _grow(fit_obj, ring):
        """Grow `ring` over the neighbouring regions whose vertices (and
        triangle centroids, within `tolerance`) the fit holds within `tight`.
        Every grown point stays within `tight` of the current fit, so a
        region joins as soon as it passes; the fit is re-fitted over all of
        them now and then (kept only when it holds `tight` too), and once
        more before giving up, to let a slightly better fit reach further."""
        grown = set(ring)
        rejected: set[int] = set()
        new = set(ring)
        last_refit = len(grown)
        while True:
            frontier = sorted({y for g in new for y in rnb[g]} - grown - rejected)
            layer = []
            for x in frontier:
                if owner[x] >= 0:
                    rejected.add(x)
                    continue
                if float(surface_distance(fit_obj, verts[reg_vids[x]]).max()) > tight or \
                        not centroid_ok(fit_obj, [x]):
                    rejected.add(x)
                    continue
                layer.append(x)
            if layer:
                grown.update(layer)
                new = set(layer)
                if len(grown) < 1.3 * last_refit:
                    continue
            elif len(grown) == last_refit:
                break
            last_refit = len(grown)
            pts = pts_of(sorted(grown))
            cand = refit_same(fit_obj, pts)
            if cand is not None and cand.max_err <= tight:
                fit_obj = cand
            else:
                fit_obj = _with_err(fit_obj, pts)
            if not layer:
                # the re-fit may now hold what the old fit did not
                new = set(grown)
                rejected = {x for x in rejected if owner[x] >= 0}
        return fit_obj, grown

    def ring_of(r):
        """Region `r` and its neighbours. Where those hold fewer than
        MIN_POINTS vertices, their neighbours too: in a staggered tessellation
        (rows of points half a step apart) every facet is a region of its own,
        and a triangle with its three neighbours has six."""
        around = set(rnb[r])
        if len(vids_of([r, *sorted(around)])) < MIN_POINTS:
            around |= {y for x in rnb[r] for y in rnb[x]}
            around.discard(r)
        return [r, *sorted(around)]

    # Seeds: a region with its surroundings whose vertices one curved surface
    # holds exactly, best fit first. Each grows layer by layer over the
    # neighbouring regions on the same surface. A ring touching a region
    # another primitive owns straddles a boundary and is no seed.
    # Ordered by the plain algebraic fits (`screen_fit`), refined only when
    # a seed's turn comes.
    seeds = []
    for r in range(n_reg):
        ring = ring_of(r)
        if len(ring) < MIN_REGIONS:
            continue
        pts = pts_of(ring)
        if len(pts) < MIN_POINTS:
            continue
        sc = screen_fit(pts, normals_of(ring), tight)
        if sc is not None:
            seeds.append((sc[0], sc[1], r, sc[2]))
    seeds.sort(key=lambda s: s[:3])

    owner = [-1] * n_reg
    spent = [False] * n_reg    # covered by a growth that was turned down
    curved = []
    # accepted fits that did not grow past their seed ring, by region set
    unproven: dict[frozenset, tuple] = {}

    def take(fit_obj, regs):
        cid = len(curved)
        for g in regs:
            owner[g] = cid
        curved.append((fit_obj, sorted(regs)))

    for _, _, r, kinds in seeds:
        if spent[r]:
            continue
        ring = ring_of(r)
        if any(owner[x] >= 0 for x in ring):
            continue
        fit_obj = exact_fit(pts_of(ring), normals_of(ring), tight, kinds)
        if fit_obj is None or not centroid_ok(fit_obj, ring):
            continue
        grown = _grow(fit_obj, ring)
        fit_obj, grown = grown
        ok = len(grown) >= MIN_REGIONS and clear_margin(fit_obj, grown)
        if ok and fit_obj.kind in ("cylinder", "cone"):
            ok = rulings(fit_obj, pts_of(sorted(grown)), tight) >= MIN_RULINGS
        ok = ok and facets_agree(fit_obj, sorted(grown))
        # A sphere or torus fits more point sets than it should (two circles
        # of any surface of revolution lie on one): it must grow well past
        # its seed ring to count.
        if ok and fit_obj.kind in ("sphere", "torus") and len(grown) < 2 * len(ring):
            ok = False
        if not ok:
            # a seed elsewhere on the same surface grows into the same set
            for g in grown:
                spent[g] = True
        elif len(grown) > len(ring):
            take(fit_obj, grown)
        else:
            sag = float(surface_distance(
                fit_obj, np.concatenate([reg_cent[g] for g in sorted(grown)])).max())
            unproven.setdefault(frozenset(grown), (sag, len(unproven), fit_obj))

    # A ring nothing grows from is weak evidence: a flat wall and the first
    # facet of the fillet on either side lie exactly on a large cylinder (on
    # two, if they are symmetric). Such fits wait until every surface that
    # does grow has taken its facets, then the ones the facets sag least from
    # go first.
    for regs, (_, _, fit_obj) in sorted(unproven.items(), key=lambda kv: kv[1][:2]):
        if all(owner[g] < 0 for g in regs):
            take(fit_obj, regs)

    if not curved:
        return [], [patch]
    out_curved = []
    for fit_obj, regs in curved:
        out_curved.append((fit_obj, sorted(patch[i] for r in regs for i in members[r])))
    # the rest, as connected components over the patch's own adjacency
    free = [owner[region[i]] < 0 for i in range(n)]
    seen = [False] * n
    rest = []
    for s in range(n):
        if not free[s] or seen[s]:
            continue
        seen[s] = True
        comp, stack = [], [s]
        while stack:
            t = stack.pop()
            comp.append(patch[t])
            for nb in adj[t]:
                if free[nb] and not seen[nb]:
                    seen[nb] = True
                    stack.append(nb)
        rest.append(sorted(comp))
    return out_curved, rest

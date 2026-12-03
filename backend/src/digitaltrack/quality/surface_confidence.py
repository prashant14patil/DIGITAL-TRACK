"""Per-vertex surface confidence of a fused body mesh, per-region completeness, multi-angle consistency, readiness.

Every vertex of the measuring mesh is projected into the fused views (depth-checked visibility, the same projection as
rgbd.consistency). From the views that actually SEE it:
  * support    : number of views whose depth (high confidence, inside the fusion mask, not grazing) lies within
                 `support_margin_m` of the vertex
  * spread     : median |measured depth - vertex depth| over the supporting views (how well the views agree there)
  * boundary   : distance to the nearest open mesh boundary (hole rim)
Classes (colours in the viewer):
  green  `observed`       support >= min_views_green, spread <= max_spread_green_m, not on a hole rim
  yellow `low_confidence` seen, but by few views, with disagreement, or on a hole rim
  red    `unobserved`     no supporting view at all (surface interpolated by the TSDF), or flagged `estimated` by a
                          surface refinement (gap bridged, not measured)

Multi-angle consistency: each fused view's depth points are compared with the final surface (signed distance along the
surface normal; + = measured depth OUTSIDE the mesh). Views are grouped by the direction they see the body from (8
sectors of 45 deg in the body frame). A sector whose median signed residual is biased means the surface seen from that
side is placed differently than from the other sides (angular distortion, a pose error or a moving limb), which a
front-view comparison cannot reveal.

Regions: experimental.body_regions (heuristic split head / trunk / arms / legs, + feet and hands as the distal ends),
seeded with the measured landmarks. Regions only summarise confidence; nothing is measured from them.

`measurement_ready` is a GEOMETRY verdict (complete and consistent enough to measure from). It is not a validation:
measurement statuses stay `unreliable` until the rig is validated against tape / known objects (CLAUDE.md).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import open3d as o3d

ALGORITHM_VERSION = "surface-confidence-0.1"
CLASSES = ("observed", "low_confidence", "unobserved")
COLOURS = {"observed": (60, 180, 75), "low_confidence": (240, 190, 40), "unobserved": (220, 50, 50)}
SECTORS = ("front", "front-left", "left", "back-left", "back", "back-right", "right", "front-right")


@dataclass(frozen=True)
class ConfidenceParams:
    support_margin_m: float = 0.015
    visible_margin_m: float = 0.04  # |d - z| beyond this on the near side = occluded (no evidence either way)
    min_views_green: int = 3
    # agreement limit for green. A fixed limit at the sensor's own noise makes "observed" meaningless (second real
    # recording: median per-pixel residual 5.1 mm; a 6 mm limit left 70 % of the trunk yellow with ~56 views each).
    # The pipeline passes noise_relative_m = 2 x that recording's median per-pixel residual; the larger limit applies.
    max_spread_green_m: float = 0.006
    noise_relative_m: float | None = None
    boundary_band_m: float = 0.015
    max_view_angle_deg: float = 75.0
    view_stride: int = 2
    sector_bias_warn_m: float = 0.003  # |median signed residual| of a viewing sector
    feet_height_m: float = 0.10
    hand_length_m: float = 0.12
    # readiness (proposed thresholds, tuned on two real recordings; see docs/architecture.md)
    ready_trunk_observed: float = 0.85
    ready_region_seen: float = 0.80  # observed + low_confidence share per limb / head region
    ready_head_seen: float = 0.70  # the head top is above the camera's view on a standing subject


def _boundary_distance(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    from scipy.spatial import cKDTree

    x = np.asarray(mesh.vertices)
    tri = np.asarray(mesh.triangles)
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    ue, c = np.unique(e, axis=0, return_counts=True)
    b = np.unique(ue[c == 1])
    if not len(b):
        return np.full(len(x), np.inf)
    return cKDTree(x[b]).query(x)[0]


def vertex_evidence(mesh: o3d.geometry.TriangleMesh, views, masks, cam_from_body, p: ConfidenceParams) -> dict:
    """Per-vertex support count, agreement spread and best viewing angle from the fused views."""
    m = o3d.geometry.TriangleMesh(mesh)
    m.compute_vertex_normals()
    x = np.asarray(m.vertices)
    n = np.asarray(m.vertex_normals)
    support = np.zeros(len(x), np.int32)
    seen = np.zeros(len(x), np.int32)
    cols = []
    cos_min = np.cos(np.radians(p.max_view_angle_deg))
    best_cos = np.zeros(len(x))
    for v, mk, t in list(zip(views, masks, cam_from_body))[::p.view_stride]:
        k = v.intrinsics
        xc = x @ t[:3, :3].T + t[:3, 3]
        z = xc[:, 2]
        ok = z > 0.1
        u = np.round(k.fx * xc[:, 0] / np.where(ok, z, 1) + k.cx).astype(int)
        r = np.round(k.fy * xc[:, 1] / np.where(ok, z, 1) + k.cy).astype(int)
        ok &= (u >= 0) & (u < k.width) & (r >= 0) & (r < k.height)
        nc = n @ t[:3, :3].T
        cosv = -np.sum(nc * xc, 1) / np.maximum(np.linalg.norm(xc, axis=1), 1e-9)
        ok &= cosv >= cos_min
        idx = np.flatnonzero(ok)
        d = v.depth_m[r[idx], u[idx]]
        good = np.isfinite(d) & (d > 0) & mk[r[idx], u[idx]]
        dz = np.where(good, d - z[idx], np.nan)
        vis = good & (dz > -p.visible_margin_m)  # not occluded by something nearer
        sup = vis & (np.abs(dz) <= p.support_margin_m)
        seen[idx[vis]] += 1
        support[idx[sup]] += 1
        col = np.full(len(x), np.nan)
        col[idx[sup]] = np.abs(dz[sup])
        cols.append(col.astype(np.float32))
        best_cos[idx[sup]] = np.maximum(best_cos[idx[sup]], cosv[idx[sup]])
    spread = np.full(len(x), np.nan)
    if cols:
        import warnings

        with warnings.catch_warnings():  # all-NaN rows (unsupported vertices) stay NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            spread = np.nanmedian(np.stack(cols, 1), axis=1)
    return {"support": support, "seen": seen, "spread_m": spread, "best_cos": best_cos}


def spread_limit(p: ConfidenceParams) -> float:
    return max(p.max_spread_green_m, p.noise_relative_m or 0.0)


def classify(ev: dict, boundary_m: np.ndarray, p: ConfidenceParams, estimated: np.ndarray | None = None) -> np.ndarray:
    """0 observed (green), 1 low_confidence (yellow), 2 unobserved (red)."""
    cls = np.ones(len(ev["support"]), np.uint8)
    green = (ev["support"] >= p.min_views_green) & (np.nan_to_num(ev["spread_m"], nan=1.0) <= spread_limit(p)) \
        & (boundary_m > p.boundary_band_m)
    cls[green] = 0
    cls[ev["support"] == 0] = 2
    if estimated is not None:
        cls[np.asarray(estimated, bool)] = 2
    return cls


def angular_consistency(mesh: o3d.geometry.TriangleMesh, view_points_body: list[np.ndarray],
                        view_dir_body: list[np.ndarray], front_xy: np.ndarray, p: ConfidenceParams,
                        max_points: int = 400) -> dict:
    """Signed residual of each view's depth vs the surface, grouped by the side the view sees the body from."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    rng = np.random.default_rng(0)
    f = np.asarray(front_xy, float)[:2] / max(np.linalg.norm(front_xy[:2]), 1e-9)
    left = np.array([-f[1], f[0]])  # +90 deg counter-clockwise seen from above
    per_sector: dict[str, list] = {s: [] for s in SECTORS}
    per_view = []
    for pts, d in zip(view_points_body, view_dir_body):
        if len(pts) < 20:
            continue
        q = pts[rng.choice(len(pts), min(max_points, len(pts)), replace=False)].astype(np.float32)
        ans = scene.compute_closest_points(o3d.core.Tensor(q))
        cp = ans["points"].numpy()
        nn = ans["primitive_normals"].numpy()
        s = np.sum((q - cp) * nn, 1)
        s = s[np.abs(s) < 0.03]  # ignore points of moved limbs / culled ghosts
        if len(s) < 10:
            continue
        # the side of the body the camera looks at = opposite of the viewing direction
        side = -np.asarray(d, float)[:2]
        ang = np.degrees(np.arctan2(side @ left, side @ f)) % 360
        sec = SECTORS[int(((ang + 22.5) % 360) // 45)]
        med = float(np.median(s))
        per_sector[sec].append(med)
        per_view.append({"sector": sec, "median_signed_m": med, "abs_p90_m": float(np.percentile(np.abs(s), 90))})
    rows = []
    for sec in SECTORS:
        v = np.array(per_sector[sec])
        rows.append({"sector": sec, "views": int(len(v)),
                     "median_signed_residual_m": float(np.median(v)) if len(v) else None,
                     "status": "no views" if not len(v) else
                     ("warn" if abs(float(np.median(v))) > p.sector_bias_warn_m else "pass")})
    biased = [r["sector"] for r in rows if r["status"] == "warn"]
    return {"sectors": rows, "biased_sectors": biased,
            "sector_bias_spread_m": float(np.ptp([r["median_signed_residual_m"] for r in rows
                                                  if r["median_signed_residual_m"] is not None]) or 0.0)
            if any(r["median_signed_residual_m"] is not None for r in rows) else None,
            "sign": "+ = measured depth lies outside the mesh surface",
            "note": "sector = the side of the body the view looks at, in the body frame (front = the side facing the "
                    "camera in the first view)"}


def region_labels(mesh: o3d.geometry.TriangleMesh, landmarks: dict, lateral_xy, subject_left_xy=None):
    """Region name per vertex (head, trunk, left/right arm, hand, leg, foot), via experimental.body_regions."""
    from ..experimental.body_regions import REGIONS, segment_regions

    x = np.asarray(mesh.vertices)
    lat = np.asarray(lateral_xy, float)[:2]
    lat /= max(np.linalg.norm(lat), 1e-9)
    fwd = np.array([-lat[1], lat[0]])
    c = np.median(x[:, :2], 0)
    xr = np.stack([(x[:, :2] - c) @ lat, (x[:, :2] - c) @ fwd, x[:, 2]], 1)  # lateral axis -> x
    lv = {k: landmarks.get(k) for k in ("neck_z", "crotch_z", "arm_separation_z") if landmarks.get(k) is not None}
    lab, info = segment_regions(xr, levels_z=lv or None)
    names = np.array(REGIONS, dtype=object)[lab]
    # body_regions calls +x "left"; make it the subject's left when that direction is known
    swapped = False
    if subject_left_xy is not None and float(np.asarray(subject_left_xy, float)[:2] @ lat) < 0:
        swapped = True
        names = np.array([n.replace("left", "@").replace("right", "left").replace("@", "right") for n in names],
                         dtype=object)
    names = names.astype("<U16")
    names[x[:, 2] < 0.10] = "feet"
    for side in ("left", "right"):
        arm = names == f"{side}_arm"
        if arm.sum() > 50:
            names[arm & (x[:, 2] <= np.min(x[arm, 2]) + 0.12)] = f"{side}_hand"
    return names, {"source": info.get("algorithm"), "left_right": "subject's left from the start direction"
                   if subject_left_xy is not None else "not determined", "swapped": swapped}


def surface_confidence(mesh: o3d.geometry.TriangleMesh, views, masks, cam_from_body, *, landmarks: dict,
                       lateral_xy, subject_left_xy=None, front_xy=None, view_points_body=None,
                       estimated: np.ndarray | None = None, trunk_profile: list | None = None,
                       p: ConfidenceParams | None = None) -> tuple[np.ndarray, dict]:
    """Return (class per vertex 0/1/2, report)."""
    p = p or ConfidenceParams()
    ev = vertex_evidence(mesh, views, masks, cam_from_body, p)
    bd = _boundary_distance(mesh)
    cls = classify(ev, bd, p, estimated)
    names, rinfo = region_labels(mesh, landmarks, lateral_xy, subject_left_xy)
    area = _vertex_area(mesh)
    regions = []
    for r in ["head", "trunk", "left_arm", "right_arm", "left_hand", "right_hand", "left_leg", "right_leg", "feet"]:
        sel = names == r
        a = float(area[sel].sum())
        if a == 0:
            regions.append({"region": r, "area_m2": 0.0, "status": "missing",
                            "observed": 0.0, "low_confidence": 0.0, "unobserved": 0.0})
            continue
        sh = {c_: float(area[sel & (cls == i)].sum() / a) for i, c_ in enumerate(CLASSES)}
        regions.append({"region": r, "area_m2": a, **sh, "median_support_views": float(np.median(ev["support"][sel]))})
    tot = float(area.sum())
    overall = {c_: float(area[cls == i].sum() / tot) for i, c_ in enumerate(CLASSES)}
    rep: dict = {"algorithm_version": ALGORITHM_VERSION, "parameters": asdict(p), "overall_area_share": overall,
                 "regions": regions, "region_split": rinfo,
                 "support_views_p05_p50": [float(np.percentile(ev["support"], 5)), float(np.median(ev["support"]))],
                 "classes": {"observed": "green: >= %d views agree within %.0f mm, not on a hole rim"
                                         % (p.min_views_green, 1000 * spread_limit(p)),
                             "low_confidence": "yellow: few views, disagreement or hole rim",
                             "unobserved": "red: no supporting view (interpolated) or estimated (gap bridged)"}}
    if view_points_body is not None and front_xy is not None:
        dirs = [np.linalg.inv(t)[:3, :3] @ np.array([0.0, 0.0, 1.0]) for t in cam_from_body]
        rep["angular_consistency"] = angular_consistency(mesh, view_points_body, dirs, front_xy, p)
    # readiness verdict (geometry only)
    reasons = []
    reg = {r["region"]: r for r in regions}
    if reg["trunk"].get("observed", 0) < p.ready_trunk_observed:
        reasons.append(f"trunk observed share {reg['trunk'].get('observed', 0):.0%} < {p.ready_trunk_observed:.0%}")
    for r in ("left_arm", "right_arm", "left_leg", "right_leg"):
        seen = reg[r].get("observed", 0) + reg[r].get("low_confidence", 0)
        if reg[r].get("status") == "missing" or seen < p.ready_region_seen:
            reasons.append(f"{r} seen share {seen:.0%} < {p.ready_region_seen:.0%}")
    hs = reg["head"].get("observed", 0) + reg["head"].get("low_confidence", 0)
    if hs < p.ready_head_seen:
        reasons.append(f"head seen share {hs:.0%} < {p.ready_head_seen:.0%}")
    if trunk_profile:
        closed = np.mean([r.get("value_m") is not None for r in trunk_profile])
        rep["trunk_profile_closed_share"] = float(closed)
        if closed < 0.8:
            reasons.append(f"only {closed:.0%} of trunk slices have a closed outline (holes cross the trunk)")
    ac = rep.get("angular_consistency")
    if ac and ac["biased_sectors"]:
        reasons.append("surface seen from " + ", ".join(ac["biased_sectors"]) + " is offset from the other sides")
    rep["measurement_ready"] = not reasons
    rep["measurement_ready_reasons"] = reasons
    rep["measurement_ready_note"] = ("geometry verdict only: complete and consistent enough to measure from; NOT a "
                                     "validation, measurement statuses stay as reported")
    return cls, {**rep, "_names": names, "_support": ev["support"], "_spread": ev["spread_m"]}


def _vertex_area(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    x = np.asarray(mesh.vertices)
    t = np.asarray(mesh.triangles)
    a = 0.5 * np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1)
    out = np.zeros(len(x))
    for k in range(3):
        np.add.at(out, t[:, k], a / 3)
    return out


def coloured_mesh(mesh: o3d.geometry.TriangleMesh, cls: np.ndarray) -> o3d.geometry.TriangleMesh:
    m = o3d.geometry.TriangleMesh(mesh)
    pal = np.array([COLOURS[c] for c in CLASSES], float) / 255.0
    m.vertex_colors = o3d.utility.Vector3dVector(pal[cls])
    m.compute_vertex_normals()
    return m

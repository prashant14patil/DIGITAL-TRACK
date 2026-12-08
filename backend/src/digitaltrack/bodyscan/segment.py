"""Stage 3: remove floor, walls and background so only the person's depth pixels remain.

1. Floor: seeded RANSAC planes (plane_ransac) on the valid depth of a few frames; the first plane whose normal is within
   `floor_max_tilt_deg` of the gravity 'up' hint (IMU, else ARKit pose, else image -y, logged) and lies below the
   camera is the floor. Its least-squares refit defines the floor frame: z up, floor at z = 0, origin below the
   camera, x along the camera's x axis.
2. Person, per frame: valid depth (confidence, depth range) -> optional empty-scene plate (keep pixels clearly
   in front of the empty scene) -> points between `floor_margin_m` and `max_height_m` above the floor -> DBSCAN
   clusters on a voxel grid of the points above `cluster_min_height_m` (floor noise cannot bridge the person to
   the wall) -> seed = the cluster nearest the camera horizontally with at least `min_subject_voxels` -> every
   cluster within `join_radius_m` joins (arms or legs split off by a gap) -> low points are added back only
   where the person stands (feet, within `foot_dilate_m` of the person's footprint).
3. Across keyframes: points farther than `subject_radius_m` from the median subject centre are dropped.

Nothing is filled or invented; every dropped share is counted in the report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import open3d as o3d

from ..rgbd.views import RGBDView


class SegmentationError(ValueError):
    pass


@dataclass(frozen=True)
class SegmentParams:
    min_confidence: int = 2  # Stray confidence 0..2; 2 = high
    depth_min_m: float = 0.3
    depth_max_m: float = 4.0
    floor_frames: int = 8
    floor_voxel_m: float = 0.02
    floor_ransac_dist_m: float = 0.02
    floor_max_tilt_deg: float = 35.0  # plane normal vs the up hint
    floor_margin_m: float = 0.02  # points closer to the floor than this are floor (lowest 2 cm of the feet go)
    max_height_m: float = 2.3
    plate_margin_m: float = 0.05  # with an empty scene: keep pixels this much in front of it
    cluster_voxel_m: float = 0.02
    cluster_eps_m: float = 0.05
    cluster_min_height_m: float = 0.10  # clusters are found above this height (floor noise cannot bridge to walls)
    min_subject_voxels: int = 150  # the seed cluster (nearest to the camera) must be at least this big
    join_radius_m: float = 0.6  # other clusters whose centre is this close (horizontally) join the person
    min_join_voxels: int = 5
    foot_dilate_m: float = 0.04  # low points (below cluster_min_height_m) kept only under/next to the person
    subject_radius_m: float = 0.7  # horizontal distance from the median subject centre


@dataclass
class Floor:
    floor_from_cam: np.ndarray  # 4x4
    normal_cam: np.ndarray  # unit, pointing up, camera frame
    camera_height_m: float
    report: dict


@dataclass
class SubjectPixels:
    view_index: int
    mask: np.ndarray  # (H, W) bool: pixels kept as the person
    points_floor: np.ndarray  # (N, 3) in the floor frame, same order as np.nonzero(mask)
    stats: dict


def valid_depth(view: RGBDView, p: SegmentParams) -> np.ndarray:
    d = view.depth_m
    m = np.isfinite(d) & (d > p.depth_min_m) & (d < p.depth_max_m)
    if view.confidence is not None:
        m &= view.confidence >= p.min_confidence
    return m


def backproject(view: RGBDView, mask: np.ndarray) -> np.ndarray:
    """Camera-frame points (OpenCV: x right, y down, z forward) of the masked pixels, in np.nonzero order."""
    k = view.intrinsics
    v, u = np.nonzero(mask)
    z = view.depth_m[v, u].astype(np.float64)
    return np.stack([(u - k.cx) / k.fx * z, (v - k.cy) / k.fy * z, z], axis=1)


def transform(t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ t[:3, :3].T + t[:3, 3]


def _floor_frame(n: np.ndarray, d: float) -> np.ndarray:
    """Plane n.x + d = 0 (camera frame, n up, d = camera height > 0) -> floor_from_cam."""
    origin = -d * n  # camera centre projected onto the plane
    x = np.array([1.0, 0.0, 0.0]) - n[0] * n
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    r = np.stack([x, y, n])
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = -r @ origin
    return t


def plane_ransac(pts: np.ndarray, dist: float, iters: int, rng: np.random.Generator):
    """Seeded RANSAC plane: (unit normal, d, inlier indices) with n . x + d = 0. Deterministic for a given rng:
    Open3D 0.20's segment_plane runs in parallel threads and gave different planes on identical input even with
    o3d.utility.random.seed (2026-12-08: 29813 vs 29873 inliers, floor normal 0.04 deg apart), which changed the
    turn tracking and every result downstream. Ties keep the first (lowest-index) hypothesis."""
    pts = np.asarray(pts, float)
    tri = rng.integers(0, len(pts), size=(iters, 3))
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    nrm = np.cross(b - a, c - a)
    s = np.linalg.norm(nrm, axis=1)
    ok = s > 1e-9
    nrm, a = nrm[ok] / s[ok, None], a[ok]
    d = -(nrm * a).sum(1)
    best, bn, bd = -1, None, 0.0
    for k in range(0, len(nrm), 64):
        cnt = (np.abs(pts @ nrm[k:k + 64].T + d[k:k + 64]) < dist).sum(0)
        m = int(np.argmax(cnt))
        if cnt[m] > best:
            best, bn, bd = int(cnt[m]), nrm[k + m], float(d[k + m])
    if bn is None:
        raise SegmentationError("plane RANSAC: all samples degenerate")
    return bn, bd, np.flatnonzero(np.abs(pts @ bn + bd) < dist)


def estimate_floor(views: list[RGBDView], up_hint_cam: np.ndarray, hint_source: str,
                   p: SegmentParams | None = None, seed: int = 0) -> Floor:
    p = p or SegmentParams()
    up = np.asarray(up_hint_cam, float)
    up /= np.linalg.norm(up)
    pick = np.linspace(0, len(views) - 1, min(p.floor_frames, len(views))).round().astype(int)
    pts = np.concatenate([backproject(views[i], valid_depth(views[i], p)) for i in pick])
    if len(pts) < 500:
        raise SegmentationError(f"only {len(pts)} valid depth points in {len(pick)} frames; cannot find the floor")
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(p.floor_voxel_m)
    rng = np.random.default_rng(seed)
    tried = []
    for _ in range(6):
        if len(pc.points) < 200:
            break
        n, d, inl = plane_ransac(np.asarray(pc.points), p.floor_ransac_dist_m, 2000, rng)
        if n @ up < 0:
            n, d = -n, -d
        tilt = float(np.degrees(np.arccos(np.clip(n @ up, -1, 1))))
        tried.append({"inliers": len(inl), "tilt_deg": round(tilt, 2), "camera_height_m": round(float(d), 3)})
        if tilt <= p.floor_max_tilt_deg and d > 0.2:
            q = np.asarray(pc.points)[inl]
            c0 = q.mean(0)
            n_ls = np.linalg.svd(q - c0)[2][-1]
            n_ls = n_ls if n_ls @ n > 0 else -n_ls
            d_ls = -float(n_ls @ c0)
            res = (q - c0) @ n_ls
            tilt_ls = float(np.degrees(np.arccos(np.clip(n_ls @ up, -1, 1))))
            rep = {"hint_source": hint_source, "up_hint_cam": [round(float(x), 5) for x in up],
                   "normal_cam": [round(float(x), 5) for x in n_ls], "tilt_vs_hint_deg": round(tilt_ls, 2),
                   "camera_height_m": round(d_ls, 4), "inliers": len(inl), "rms_m": round(float(res.std()), 4),
                   "frames_used": [int(i) for i in pick], "planes_tried": tried}
            return Floor(_floor_frame(n_ls, d_ls), n_ls, d_ls, rep)
        pc = pc.select_by_index(inl, invert=True)
    raise SegmentationError(f"no floor plane within {p.floor_max_tilt_deg} deg of the up hint ({hint_source}) "
                            f"below the camera; planes tried: {tried}. Is the floor visible in the recording?")


def empty_scene_plate(views: list[RGBDView], p: SegmentParams | None = None) -> np.ndarray:
    """Per-pixel median depth of an empty-scene recording (0 where never valid)."""
    p = p or SegmentParams()
    st = np.stack([np.where(valid_depth(v, p), v.depth_m, np.nan) for v in views])
    with np.errstate(all="ignore"):
        med = np.nanmedian(st, axis=0)
    return np.where(np.isfinite(med), med, 0.0).astype(np.float32)


def _voxel_labels(pts: np.ndarray, p: SegmentParams) -> np.ndarray:
    """DBSCAN cluster label per point, computed on voxel centroids (-1 = noise)."""
    keys = np.floor(pts / p.cluster_voxel_m).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cent = np.zeros((len(uniq), 3))
    np.add.at(cent, inv, pts)
    cent /= np.bincount(inv, minlength=len(uniq))[:, None]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cent))
    lab = np.asarray(pc.cluster_dbscan(p.cluster_eps_m, 3, print_progress=False))
    return lab[inv], lab


def segment_view(view: RGBDView, floor: Floor, p: SegmentParams | None = None,
                 plate: np.ndarray | None = None) -> SubjectPixels:
    p = p or SegmentParams()
    m = valid_depth(view, p)
    n_valid = int(m.sum())
    if plate is not None:
        if plate.shape != m.shape:
            raise SegmentationError(f"empty-scene plate {plate.shape} != depth {m.shape}")
        m &= (plate <= 0) | (view.depth_m < plate - p.plate_margin_m)
    n_fg = int(m.sum())
    pts = transform(floor.floor_from_cam, backproject(view, m))
    h = pts[:, 2]
    keep_h = (h > p.floor_margin_m) & (h < p.max_height_m)
    v, u = np.nonzero(m)
    v, u, pts = v[keep_h], u[keep_h], pts[keep_h]
    stats = {"valid": n_valid, "after_plate": n_fg if plate is not None else None, "above_floor": int(len(pts))}
    if len(pts) < 50:
        raise SegmentationError(f"view {view.index}: only {len(pts)} points above the floor")
    high = pts[:, 2] >= p.cluster_min_height_m
    hi_idx = np.nonzero(high)[0]
    if len(hi_idx) < 50:
        raise SegmentationError(f"view {view.index}: only {len(hi_idx)} points above {p.cluster_min_height_m} m")
    lab_pts, lab_vox = _voxel_labels(pts[hi_idx], p)
    info = []
    for c in np.unique(lab_vox[lab_vox >= 0]):
        sel = lab_pts == c
        xy = np.median(pts[hi_idx[sel], :2], axis=0)
        info.append({"label": int(c), "voxels": int((lab_vox == c).sum()), "points": int(sel.sum()),
                     "centre_xy": xy, "dist": float(np.linalg.norm(xy))})  # camera is above (0, 0)
    seeds = [c for c in info if c["voxels"] >= p.min_subject_voxels]
    if not seeds:
        raise SegmentationError(f"view {view.index}: no cluster with >= {p.min_subject_voxels} voxels "
                                f"(largest: {sorted((c['voxels'] for c in info), reverse=True)[:5]})")
    seed = min(seeds, key=lambda c: c["dist"])
    joined = [c for c in info if c["voxels"] >= p.min_join_voxels
              and np.linalg.norm(c["centre_xy"] - seed["centre_xy"]) <= p.join_radius_m]
    keep = np.zeros(len(pts), bool)
    keep[hi_idx[np.isin(lab_pts, [c["label"] for c in joined])]] = True
    # low points (feet, shoe soles): only where the person stands, never the open floor
    cell = p.cluster_voxel_m
    occ = {tuple(k) for k in np.floor(pts[keep, :2] / cell).astype(np.int64)}
    r = int(np.ceil(p.foot_dilate_m / cell))
    occ = {(a + i, b + j) for a, b in occ for i in range(-r, r + 1) for j in range(-r, r + 1)}
    low_idx = np.nonzero(~high)[0]
    low_cells = np.floor(pts[low_idx, :2] / cell).astype(np.int64)
    keep[low_idx[np.array([tuple(k) in occ for k in low_cells], bool)]] = True
    mask = np.zeros_like(m)
    mask[v[keep], u[keep]] = True
    stats.update({"clusters": len(info), "clusters_joined": len(joined), "subject_points": int(keep.sum()),
                  "low_points_kept": int(keep[low_idx].sum()), "subject_distance_m": round(seed["dist"], 3)})
    return SubjectPixels(view.index, mask, pts[keep], stats)


def limit_to_subject(subjects: list[SubjectPixels], p: SegmentParams | None = None) -> dict:
    """Drop points farther than subject_radius_m (horizontally) from the median subject centre. In place."""
    p = p or SegmentParams()
    centre = np.median(np.array([np.median(s.points_floor[:, :2], axis=0) for s in subjects]), axis=0)
    dropped = []
    for s in subjects:
        r = np.linalg.norm(s.points_floor[:, :2] - centre, axis=1)
        keep = r <= p.subject_radius_m
        if not keep.all():
            v, u = np.nonzero(s.mask)
            s.mask[v[~keep], u[~keep]] = False
            s.points_floor = s.points_floor[keep]
        s.stats["dropped_outside_radius"] = int((~keep).sum())
        dropped.append(int((~keep).sum()))
    return {"subject_centre_floor_m": [round(float(x), 4) for x in centre], "radius_m": p.subject_radius_m,
            "points_dropped_per_view": dropped}


def params_dict(p: SegmentParams) -> dict:
    return asdict(p)

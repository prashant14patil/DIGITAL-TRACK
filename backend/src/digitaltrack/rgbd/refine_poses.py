"""Small residual pose correction: per-view robust point-to-plane ICP against the OTHER views' depth points.

Why: the feature pose graph (rgbd.track) leaves per-view errors of ~1-2 deg / a few mm (edge residual p95 on the real
recordings). TSDF fusion then averages the same surface placed at slightly different positions, which blurs small
contours and forces a wide truncation band (3 cm) to avoid folds. Aligning every view's own depth to the consensus of
the other views removes part of that scatter.

Target = raw back-projected depth points of the other views (voxel-averaged), NOT the fused TSDF mesh: the projective
TSDF surface is biased outward at silhouettes (docs/architecture.md), and on a synthetic box aligning views to it
pushed each view towards its own camera, so re-fusing inflated the object a little more every round. Views are split
into `groups` interleaved groups; a view is aligned to the points of the other groups only (never to itself).

Rules (CLAUDE.md: "ICP/refinement only for small residual correction; large corrections => flag"):
  * the correction is rigid per view (a rigid transform cannot change a body dimension);
  * gauge: the mean correction over all views is removed, so the pose graph's body frame is kept;
  * the TOTAL correction relative to the pose-graph pose is bounded (rotation, p95 shift of the view's own surface);
    a view that needs more keeps its pose-graph pose and is listed as rejected (the share is a quality check);
  * a robust (Tukey) kernel and a short correspondence distance keep moving arms and ghost surfaces from pulling the
    torso; poor overlap (fitness) => rejected;
  * nothing is added to or removed from the depth data; every per-view correction is returned for the run log.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import open3d as o3d

from ..geometry.transforms import invert, transform_points
from .views import RGBDView, backproject

ALGORITHM_VERSION = "pose-refine-icp-0.2"


@dataclass(frozen=True)
class PoseRefineParams:
    iterations: int = 1
    groups: int = 4  # a view is aligned to the depth points of the other groups (interleaved)
    target_voxel_m: float = 0.003
    normal_radius_m: float = 0.02
    max_corr_m: float = 0.02
    tukey_k_m: float = 0.008
    icp_max_iter: int = 30
    max_rotation_deg: float = 3.0  # total correction bound vs the pose-graph pose
    max_translation_m: float = 0.02  # p95 displacement of the view's own surface points by the total correction
    min_fitness: float = 0.5  # share of a view's points with a correspondence within max_corr_m after ICP
    min_points: int = 300
    max_rejected_fraction: float = 0.2  # above => quality warning: the pose graph is not good enough to refine


def _rot_deg(m: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(m[:3, :3]) - 1) / 2, -1.0, 1.0))))


def _targets(body_pts: list[np.ndarray], p: PoseRefineParams) -> list[o3d.geometry.PointCloud]:
    """One target cloud per group: voxel-averaged points of every view NOT in that group, with normals."""
    out = []
    for g in range(p.groups):
        pts = [q for k, q in enumerate(body_pts) if k % p.groups != g and len(q)]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(pts) if pts else np.zeros((0, 3))))
        pc = pc.voxel_down_sample(p.target_voxel_m)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=p.normal_radius_m, max_nn=30))
        out.append(pc)
    return out


def refine_once(views: list[RGBDView], masks: list[np.ndarray], cam_from_body: list[np.ndarray],
                original: list[np.ndarray], p: PoseRefineParams) -> tuple[list[np.ndarray], list[dict]]:
    """One ICP round of every view against the other groups' points. Returns new poses and per-view records."""
    body_pts = [transform_points(invert(t), backproject(v, m)) for v, m, t in zip(views, masks, cam_from_body)]
    targets = _targets(body_pts, p)
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane(
        o3d.pipelines.registration.TukeyLoss(k=p.tukey_k_m))
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=p.icp_max_iter)
    cand: list[np.ndarray | None] = []
    recs = []
    for k, (pts, t) in enumerate(zip(body_pts, cam_from_body)):
        tgt = targets[k % p.groups]
        rec = {"view": k, "points": int(len(pts))}
        if len(pts) < p.min_points:
            cand.append(None)
            recs.append({**rec, "status": "kept", "reason": "too few depth points"})
            continue
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        before = o3d.pipelines.registration.evaluate_registration(src, tgt, p.max_corr_m, np.eye(4))
        r = o3d.pipelines.registration.registration_icp(src, tgt, p.max_corr_m, np.eye(4), est, crit)
        delta = np.asarray(r.transformation)  # X_body_new = delta @ X_body_old
        cand.append(t @ invert(delta))
        recs.append({**rec, "fitness_before": float(before.fitness), "fitness_after": float(r.fitness),
                     "rmse_before_m": float(before.inlier_rmse), "rmse_after_m": float(r.inlier_rmse)})
    # gauge: aligning every view to a consensus surface leaves the common frame free (all views and the surface can
    # drift together). Remove the mean body-frame correction so the pose graph's body frame (origin at the rotation
    # centre, view 0 orientation) is kept; only RELATIVE corrections between views remain.
    corr = [invert(c) @ t0 for c, t0 in zip(cand, original) if c is not None]  # body-frame motion vs graph pose
    g = np.eye(4)
    if corr:
        u, _, vt = np.linalg.svd(np.mean([c[:3, :3] for c in corr], axis=0))
        g[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        g[:3, 3] = np.mean([c[:3, 3] for c in corr], axis=0)
    out = []
    for k, (v, m, c, t0, rec) in enumerate(zip(views, masks, cand, original, recs)):
        if c is None:
            out.append(cam_from_body[k])
            continue
        new = c @ g  # X_body = inv(g) @ corr @ X_graph: the mean correction is cancelled
        # total correction vs the pose-graph pose, as a body-frame motion of this view's own surface points
        total = invert(new) @ t0
        p0 = transform_points(invert(t0), backproject(v, m))
        moved = np.linalg.norm(transform_points(total, p0) - p0, axis=1)
        rot, shift = _rot_deg(total), float(np.percentile(moved, 95))
        rec.update({"total_rotation_deg": rot, "surface_shift_p95_m": shift})
        if rot > p.max_rotation_deg or shift > p.max_translation_m:
            out.append(t0)
            rec.update(status="rejected", reason="correction larger than the small-residual bound")
        elif rec["fitness_after"] < p.min_fitness:
            out.append(t0)
            rec.update(status="rejected", reason=f"overlap {rec['fitness_after']:.2f} < {p.min_fitness}")
        else:
            out.append(new)
            rec["status"] = "refined"
    return out, recs


def refine_poses(views: list[RGBDView], masks: list[np.ndarray], cam_from_body: list[np.ndarray],
                 p: PoseRefineParams | None = None) -> tuple[list[np.ndarray], dict]:
    """Refine camera_from_body for every view (masks = the depth pixels that are fused)."""
    p = p or PoseRefineParams()
    original = [np.asarray(t, float) for t in cam_from_body]
    poses, recs = list(original), []
    for _ in range(p.iterations):
        poses, recs = refine_once(views, masks, poses, original, p)
    st = [r["status"] for r in recs]
    ok = [r for r in recs if r["status"] == "refined"]
    rot = np.array([r["total_rotation_deg"] for r in ok]) if ok else np.zeros(1)
    tr = np.array([r["surface_shift_p95_m"] for r in ok]) if ok else np.zeros(1)
    fb = np.array([r["rmse_before_m"] for r in recs if "rmse_before_m" in r] or [np.nan])
    fa = np.array([r["rmse_after_m"] for r in recs if "rmse_after_m" in r] or [np.nan])
    rejected = st.count("rejected")
    info = {"algorithm_version": ALGORITHM_VERSION, "parameters": asdict(p), "views": len(recs),
            "accepted": st.count("refined"), "rejected": rejected, "kept": st.count("kept"),
            "rejected_fraction": rejected / max(len(recs), 1),
            "rot_deg_p50_p95": [float(np.median(rot)), float(np.percentile(rot, 95))],
            "surface_shift_p95_mm_p50_p95": [1000 * float(np.median(tr)), 1000 * float(np.percentile(tr, 95))],
            "inlier_rmse_mm_median_before_after": [1000 * float(np.nanmedian(fb)), 1000 * float(np.nanmedian(fa))],
            "per_view": recs,
            "note": "rigid per-view correction of the pose-graph pose; bounded; rejected views keep their pose-graph pose"}
    return poses, info

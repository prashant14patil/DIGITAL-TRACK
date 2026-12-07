"""Stage 5: register the partial clouds into one 360-degree body with Open3D ICP, then clean and downsample.

Fixed camera + person turning: only the body moves, so each keyframe cloud (floor frame) is registered to the
next one. Steps:

1. Pairwise start: RGB-feature match of the pair, else the relative pose from the stage-2 turn tracking, else a
   yaw search. Then ICP coarse-to-fine (`voxels_m`): point-to-plane at the coarsest level, coloured ICP on the finer
   levels when the clouds carry RGB (plain geometric ICP slides along the near-cylindrical body and under-rotates:
   about 14 % on the 2026-12-01 recording). The start is a rotation about the vertical axis
   through the source centroid; several start yaws around the predicted step (previous step; +-40 deg for the
   first pair, direction unknown) are tried at the coarsest level and the best fitness wins.
2. Extra edges: skip edges k -> k+2 and loop-closure edges (last frames -> first frames, started from the chained
   estimate), all marked uncertain so the optimiser may prune them.
3. Open3D pose-graph optimisation (Levenberg-Marquardt, line process), node 0 fixed.
4. Fused cloud: every keyframe cloud moved by its pose, merged, voxel-downsampled, statistical outliers removed.

Self-checks (each pass / warn / fail with value and threshold): pair fitness, loop closure found and its error
before optimisation, total turn, largest angular gap between keyframes, tilt of each step (the turn should be
about the vertical), edge residuals after optimisation, and a split-half check (even vs odd keyframes) that shows
doubled surfaces from sway. The rigid model cannot remove sway; stage 6 (body model fit) is meant to absorb it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import open3d as o3d

from .clouds import PartialCloud

reg = o3d.pipelines.registration


class FusionError(ValueError):
    pass


@dataclass(frozen=True)
class FuseParams:
    voxels_m: tuple[float, ...] = (0.03, 0.015, 0.008)
    max_corr_factor: float = 2.0  # ICP correspondence distance = factor * voxel
    icp_iters: tuple[int, ...] = (40, 30, 30)
    first_search_deg: float = 40.0
    search_deg: float = 15.0
    search_step_deg: float = 5.0
    use_color: bool = True  # coloured ICP (Park et al. 2017, Open3D) on the finer levels when both clouds have colours
    color_lambda: float = 0.968  # weight of the geometric term in coloured ICP (Open3D default)
    use_features: bool = True  # start each pair from RGB-feature matches (rgbd.track) when both clouds have them
    max_icp_departure_deg: float = 2.0  # ICP may refine a feature start by at most this; else the feature pose wins
    min_pair_fitness: float = 0.3
    skip_edges: bool = True
    loop_frames: int = 3
    loop_min_fitness: float = 0.4
    loop_max_correction_deg: float = 25.0
    loop_min_chain_deg: float = 300.0  # a loop edge closes the turn only between frames this far apart (chained)
    edge_prune_threshold: float = 0.25
    fused_voxel_m: float = 0.005
    outlier_nb: int = 20
    outlier_std: float = 2.0
    min_turn_deg: float = 330.0
    max_gap_deg: float = 25.0
    max_step_tilt_deg: float = 5.0
    max_edge_residual_deg: float = 2.0
    max_edge_residual_mm: float = 20.0


@dataclass
class FusionResult:
    poses: list[np.ndarray]  # per keyframe: keyframe floor coords -> keyframe-0 floor coords
    fused: o3d.geometry.PointCloud
    report: dict


def yaw_deg(t: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(t[1, 0], t[0, 0])))


def tilt_deg(t: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(t[2, 2], -1.0, 1.0))))


def rz_about(deg: float, c_xy) -> np.ndarray:
    a = np.radians(deg)
    r = np.eye(4)
    r[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    c = np.array([c_xy[0], c_xy[1], 0.0])
    r[:3, 3] = c - r[:3, :3] @ c
    return r


def _check(name: str, status: str, value, threshold, message: str) -> dict:
    return {"name": name, "status": status, "value": value, "threshold": threshold, "message": message}


def _pyramid(pc: PartialCloud, p: FuseParams, as_target: bool = False) -> list[o3d.geometry.PointCloud]:
    src = pc.target if (as_target and pc.target is not None) else pc.cloud
    out = []
    for v in p.voxels_m:
        d = src.voxel_down_sample(v)
        d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.5 * v, max_nn=30))
        d.orient_normals_towards_camera_location(pc.camera_floor)
        out.append(d)
    return out


def _icp(src, tgt, init, dist, iters, color_lambda: float | None = None):
    crit = reg.ICPConvergenceCriteria(max_iteration=iters)
    if color_lambda is not None and src.has_colors() and tgt.has_colors():
        try:
            return reg.registration_colored_icp(src, tgt, dist, init,
                                                reg.TransformationEstimationForColoredICP(
                                                    lambda_geometric=color_lambda), crit)
        except RuntimeError:  # Open3D raises when no correspondences; geometric ICP then reports fitness 0
            pass
    return reg.registration_icp(src, tgt, dist, init, reg.TransformationEstimationPointToPlane(), crit)


_TRACK = None


def feature_transform(fa, fb, i: int, j: int):
    """RGB-feature registration (legacy rgbd.track: SIFT lifted by depth, 2-point RANSAC, yaw + xyz) of a onto b."""
    global _TRACK
    from ..rgbd.track import TrackParams, register_features
    _TRACK = _TRACK or TrackParams()
    if fa is None or fb is None:
        return None
    return register_features(fa, fb, i, j, "bodyscan", _TRACK)


def _angle(t: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(t[:3, :3]) - 1) / 2, -1.0, 1.0))))


def register(src_pyr, tgt_pyr, base: np.ndarray, centre_deg: float, search_deg: float, p: FuseParams,
             feat=None, trusted: bool = False, refine_features: bool = True) -> dict:
    """ICP of source onto target. Start, in order: the RGB-feature transform when `feat` (a legacy PairResult) is
    ok; `base` alone when `trusted` (relative pose from the stage-2 turn tracking); else Rz(centre +- search) about
    the moved source centroid, then `base`. From a texture-based start (features or tracking) ICP may only refine:
    if it departs more than max_icp_departure_deg, the start is kept (ICP slid along the body)."""
    init = "yaw_search"
    if feat is not None and feat.ok and not refine_features:  # texture pose as is (no ICP slide can accumulate)
        t = np.asarray(feat.transform).copy()
        dist = p.max_corr_factor * p.voxels_m[-1]
        ev = reg.evaluate_registration(src_pyr[-1], tgt_pyr[-1], dist, t)
        return {"init": "rgb_features", "feature_inliers": feat.inliers, "T": t, "fitness": float(ev.fitness),
                "rmse_mm": float(ev.inlier_rmse * 1000),
                "info": reg.get_information_matrix_from_point_clouds(src_pyr[-1], tgt_pyr[-1], dist, t)}
    if feat is not None and feat.ok:
        base, centre_deg, search_deg, trusted, init = feat.transform, 0.0, 0.0, True, "rgb_features"
    elif trusted:
        centre_deg, search_deg, init = 0.0, 0.0, "turn_tracking"
    c = (np.asarray(src_pyr[0].points).mean(0) @ base[:3, :3].T + base[:3, 3])[:2]
    offs = np.arange(centre_deg - search_deg, centre_deg + search_deg + 1e-9, p.search_step_deg)
    d0 = p.max_corr_factor * p.voxels_m[0]
    cands = []
    for o in offs:
        r = _icp(src_pyr[0], tgt_pyr[0], rz_about(o, c) @ base, d0, p.icp_iters[0])
        cands.append((r.fitness, -r.inlier_rmse, float(o), r.transformation))
    top = max(c_[0] for c_ in cands)
    best = max((c_ for c_ in cands if c_[0] >= top - 0.02), key=lambda c_: c_[1])
    t = best[3]
    for lvl in range(1, len(p.voxels_m)):
        r = _icp(src_pyr[lvl], tgt_pyr[lvl], t, p.max_corr_factor * p.voxels_m[lvl], p.icp_iters[lvl],
                 p.color_lambda if p.use_color else None)
        t = r.transformation
    t = np.asarray(t)
    out = {"init": init, "start_yaw_deg": best[2]}
    if init == "rgb_features":
        out["feature_inliers"] = feat.inliers
    if trusted:
        dep = _angle(t @ np.linalg.inv(base))
        out["icp_departure_deg"] = round(dep, 2)
        if dep > p.max_icp_departure_deg:
            t = np.asarray(base).copy()  # ICP slid along the body; keep the texture-constrained start
            out["icp_rejected"] = True
    dist = p.max_corr_factor * p.voxels_m[-1]
    info = reg.get_information_matrix_from_point_clouds(src_pyr[-1], tgt_pyr[-1], dist, t)
    ev = reg.evaluate_registration(src_pyr[-1], tgt_pyr[-1], dist, t)
    out.update({"T": t, "info": info, "fitness": float(ev.fitness), "rmse_mm": float(ev.inlier_rmse * 1000)})
    return out


def _feat(clouds: list[PartialCloud], i: int, j: int, p: FuseParams):
    if not p.use_features:
        return None
    return feature_transform(clouds[i].features, clouds[j].features, i, j)


def fuse(clouds: list[PartialCloud], p: FuseParams | None = None, progress=None,
         init_poses: list[np.ndarray | None] | None = None) -> FusionResult:
    """`init_poses`: optional per-keyframe pose (keyframe -> first keyframe coords) from the stage-2 turn tracking;
    consecutive pairs then start from their relative tracked pose instead of a yaw search."""
    p = p or FuseParams()
    n = len(clouds)
    if n < 3:
        raise FusionError(f"need at least 3 keyframe clouds, got {n}")
    pyr = [_pyramid(c, p) for c in clouds]
    tpyr = [_pyramid(c, p, as_target=True) for c in clouds]
    pg = reg.PoseGraph()
    odo = [np.eye(4)]  # odo[k]: keyframe-0 coords -> keyframe-k coords (chained)
    pg.nodes.append(reg.PoseGraphNode(np.eye(4)))
    edges, checks = [], []
    pred, search = 0.0, p.first_search_deg
    low_fit = []
    for k in range(n - 1):
        tracked = init_poses is not None and init_poses[k] is not None and init_poses[k + 1] is not None
        base = np.linalg.inv(init_poses[k + 1]) @ init_poses[k] if tracked else np.eye(4)
        # tracked starts (dense tracking + loop closure) beat direct features between keyframes ~10 deg apart
        feat = None if tracked else _feat(clouds, k, k + 1, p)
        r = register(pyr[k], tpyr[k + 1], base, pred, search, p, feat, trusted=tracked)
        step = yaw_deg(r["T"])
        pred, search = step, p.search_deg
        odo.append(r["T"] @ odo[-1])
        pg.nodes.append(reg.PoseGraphNode(np.linalg.inv(odo[-1])))
        pg.edges.append(reg.PoseGraphEdge(k, k + 1, r["T"], r["info"], uncertain=False))
        edges.append({"kind": "odometry", "source": k, "target": k + 1, "yaw_deg": round(step, 2),
                      "tilt_deg": round(tilt_deg(r["T"]), 2), "fitness": round(r["fitness"], 3),
                      "rmse_mm": round(r["rmse_mm"], 2), "init": r["init"],
                      "feature_inliers": r.get("feature_inliers"), "icp_departure_deg": r.get("icp_departure_deg"),
                      "icp_rejected": r.get("icp_rejected", False), "T": r["T"]})
        if r["fitness"] < p.min_pair_fitness:
            low_fit.append((k, r["init"]))
        if progress:
            progress(f"pair {k + 1}/{n - 1}: yaw {step:+.1f} deg, fitness {r['fitness']:.2f}")
    blind = [k for k, how in low_fit if how == "yaw_search"]
    checks.append(_check("pair_fitness", "fail" if blind else ("warn" if low_fit else "pass"),
                         min(e["fitness"] for e in edges), p.min_pair_fitness,
                         (f"low geometric overlap with no texture-based start: pairs {blind}" if blind else
                          f"low geometric overlap at texture-based poses (moving arms or sway): pairs "
                          f"{[k for k, _ in low_fit]}") if low_fit else "all consecutive pairs overlap"))

    if p.skip_edges:
        for k in range(n - 2):
            tracked = init_poses is not None and init_poses[k] is not None and init_poses[k + 2] is not None
            base = (np.linalg.inv(init_poses[k + 2]) @ init_poses[k]) if tracked else edges[k + 1]["T"] @ edges[k]["T"]
            r = register(pyr[k], tpyr[k + 2], base, 0.0, p.search_deg / 2, p,
                         None if tracked else _feat(clouds, k, k + 2, p), trusted=tracked)
            if r["fitness"] >= p.min_pair_fitness:
                pg.edges.append(reg.PoseGraphEdge(k, k + 2, r["T"], r["info"], uncertain=True))
                edges.append({"kind": "skip", "source": k, "target": k + 2, "yaw_deg": round(yaw_deg(r["T"]), 2),
                              "fitness": round(r["fitness"], 3), "rmse_mm": round(r["rmse_mm"], 2), "T": r["T"]})

    loops = []
    chain = np.concatenate([[0.0], np.cumsum([e["yaw_deg"] for e in edges if e["kind"] == "odometry"])])
    for j in range(n - 1, max(n - 1 - p.loop_frames, n // 2), -1):
        for i in range(0, min(p.loop_frames, n // 2)):
            if abs(chain[j] - chain[i]) < p.loop_min_chain_deg:
                loops.append({"source": j, "target": i, "accepted": False,
                              "reason": f"chained angle {abs(chain[j] - chain[i]):.1f} deg < "
                                        f"{p.loop_min_chain_deg}: not a closed turn"})
                continue
            base = odo[i] @ np.linalg.inv(odo[j])
            r = register(pyr[j], tpyr[i], base, 0.0, p.search_deg, p, _feat(clouds, j, i, p))
            corr = r["T"] @ np.linalg.inv(base)
            rec = {"source": j, "target": i, "fitness": round(r["fitness"], 3), "rmse_mm": round(r["rmse_mm"], 2),
                   "closure_error_deg": round(yaw_deg(corr), 2),
                   "closure_error_mm": round(float(np.linalg.norm(corr[:3, 3])) * 1000, 1)}
            ok = r["fitness"] >= p.loop_min_fitness and abs(yaw_deg(corr)) <= p.loop_max_correction_deg
            rec["accepted"] = bool(ok)
            loops.append(rec)
            if ok:
                pg.edges.append(reg.PoseGraphEdge(j, i, r["T"], r["info"], uncertain=True))
                edges.append({"kind": "loop", "source": j, "target": i, "yaw_deg": round(yaw_deg(r["T"]), 2),
                              "fitness": rec["fitness"], "rmse_mm": rec["rmse_mm"], "T": r["T"]})
    acc = [lp for lp in loops if lp["accepted"]]
    checks.append(_check("chained_turn_deg", "pass" if abs(chain[-1]) >= p.loop_min_chain_deg else "fail",
                         round(abs(float(chain[-1])), 1), p.loop_min_chain_deg,
                         "turn from consecutive pairs before optimisation"))
    checks.append(_check("loop_closure", "pass" if acc else "fail", len(acc), ">= 1",
                         "start and end of the turn registered to each other" if acc else
                         "end of the turn could not be registered to its start: incomplete turn or drift"))
    if acc:
        worst = max(abs(lp["closure_error_deg"]) for lp in acc)
        checks.append(_check("loop_closure_error_deg", "pass" if worst <= 10 else "warn", worst, 10,
                             "chained drift before optimisation, largest over accepted loop edges"))

    dist = p.max_corr_factor * p.voxels_m[-1]
    reg.global_optimization(pg, reg.GlobalOptimizationLevenbergMarquardt(),
                            reg.GlobalOptimizationConvergenceCriteria(),
                            reg.GlobalOptimizationOption(max_correspondence_distance=dist,
                                                         edge_prune_threshold=p.edge_prune_threshold,
                                                         reference_node=0))
    poses = [np.asarray(nd.pose).copy() for nd in pg.nodes]
    kept = {(int(e.source_node_id), int(e.target_node_id)) for e in pg.edges}

    steps = [inv @ poses[k] for k, inv in ((k, np.linalg.inv(poses[k + 1])) for k in range(n - 1))]
    step_yaw = [yaw_deg(s) for s in steps]
    step_tilt = [tilt_deg(s) for s in steps]
    total = float(np.sum(step_yaw))
    sign = 1.0 if total >= 0 else -1.0
    ang = np.concatenate([[0.0], np.cumsum(step_yaw)]) * sign
    pos = np.sort(np.mod(ang, 360.0))
    gaps = np.diff(np.concatenate([pos, [pos[0] + 360.0]]))
    max_gap = float(gaps.max())
    checks.append(_check("total_turn_deg", "pass" if abs(total) >= p.min_turn_deg else "fail",
                         round(abs(total), 1), p.min_turn_deg, "turn from first to last keyframe"))
    checks.append(_check("max_angular_gap_deg", "pass" if max_gap <= p.max_gap_deg else "warn",
                         round(max_gap, 1), p.max_gap_deg, "largest angle between neighbouring keyframes (0-360)"))
    worst_tilt = float(max(step_tilt))
    checks.append(_check("max_step_tilt_deg", "pass" if worst_tilt <= p.max_step_tilt_deg else "warn",
                         round(worst_tilt, 2), p.max_step_tilt_deg,
                         "rotation between keyframes should be about the vertical (gravity) axis"))

    res = []
    for e in edges:
        e["kept_after_optimisation"] = (e["source"], e["target"]) in kept
        implied = np.linalg.inv(poses[e["target"]]) @ poses[e["source"]]
        d = e["T"] @ np.linalg.inv(implied)
        e["residual_deg"] = round(float(np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))), 3)
        e["residual_mm"] = round(float(np.linalg.norm(d[:3, 3])) * 1000, 2)
        if e["kind"] == "odometry" or e["kept_after_optimisation"]:
            res.append((e["residual_deg"], e["residual_mm"]))
    rd, rm = max(r[0] for r in res), max(r[1] for r in res)
    checks.append(_check("edge_residual_deg", "pass" if rd <= p.max_edge_residual_deg else "warn", rd,
                         p.max_edge_residual_deg, "largest disagreement between an edge and the optimised poses"))
    checks.append(_check("edge_residual_mm", "pass" if rm <= p.max_edge_residual_mm else "warn", rm,
                         p.max_edge_residual_mm, "largest disagreement between an edge and the optimised poses"))

    moved = []
    for c, t in zip(clouds, poses):
        q = o3d.geometry.PointCloud(c.cloud)
        q.transform(t)
        moved.append(q)
    halves = []
    for par in (0, 1):
        h = o3d.geometry.PointCloud()
        for k in range(par, n, 2):
            h += moved[k]
        halves.append(h.voxel_down_sample(p.fused_voxel_m))
    dd = np.asarray(halves[1].compute_point_cloud_distance(halves[0]))
    dd = dd[dd < 0.05]  # parts only one half saw are not a disagreement
    split = {"median_mm": round(float(np.median(dd)) * 1000, 2), "p95_mm": round(float(np.percentile(dd, 95)) * 1000, 2),
             "points_compared": int(len(dd)), "note": "odd keyframes vs even keyframes; distances >= 5 cm excluded"}
    checks.append(_check("split_half_p95_mm", "pass" if split["p95_mm"] <= 15 else "warn", split["p95_mm"], 15,
                         "doubled surfaces between halves (sway, arm motion or misregistration)"))

    allpc = o3d.geometry.PointCloud()
    for q in moved:
        allpc += q
    n_raw = len(allpc.points)
    fused = allpc.voxel_down_sample(p.fused_voxel_m)
    n_vox = len(fused.points)
    fused, _ = fused.remove_statistical_outlier(p.outlier_nb, p.outlier_std)
    fused.normalize_normals()

    report = {
        "params": asdict(p), "keyframes": n,
        "edges": [{k: v for k, v in e.items() if k != "T"} for e in edges],
        "loop_candidates": loops,
        "step_yaw_deg": [round(x, 2) for x in step_yaw], "step_tilt_deg": [round(x, 2) for x in step_tilt],
        "angle_deg": [round(float(a), 2) for a in ang], "turn_direction": "counter-clockwise (seen from above)"
        if sign > 0 else "clockwise (seen from above)",
        "split_half": split,
        "points": {"merged": n_raw, "after_voxel": n_vox, "after_outlier_removal": len(fused.points)},
        "poses": [[[round(float(x), 6) for x in row] for row in t] for t in poses],
        "checks": checks,
        "status": "fail" if any(c["status"] == "fail" for c in checks) else
                  ("warn" if any(c["status"] == "warn" for c in checks) else "pass"),
    }
    return FusionResult(poses, fused, report)

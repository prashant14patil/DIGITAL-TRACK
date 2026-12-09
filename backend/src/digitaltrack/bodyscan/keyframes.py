"""Stage 2: keep about N sharp, high-confidence keyframes, about one per 360/N degrees of rotation.

Frame quality score (both strategies):

  score = confidence_fraction * sqrt(min(sharpness / median_sharpness, 2))   (sharpness term only if RGB given)

confidence_fraction = share of pixels in the central image region with the highest depth confidence (2), or with
valid depth when the recording has no confidence maps. Sharpness = variance of the Laplacian of the grey RGB image
in the same central region.

Spacing strategies:
- "angle" (default): a coarse pre-pass tracks the turn angle of EVERY loaded frame (stage 3 segmentation + coarse
  ICP at `track_voxel_m` against an anchor frame that moves on every `anchor_step_deg`); the turn is cut into N
  equal angular bins over the first 360 degrees and the best-scoring frame of each bin is kept. Needed because
  people turn unevenly (stops and quick steps measured on real recordings 2026-12-07). The coarse angles only
  choose frames; the final angles come from stage 5.
- "time": N equal time bins over the turn window (steady turn assumed).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..rgbd.views import RGBDView
from .clouds import PartialCloud
from .fuse import FuseParams, _pyramid, feature_transform, register, yaw_deg


class KeyframeError(ValueError):
    pass


@dataclass(frozen=True)
class KeyframeParams:
    n_keyframes: int = 36
    spacing: str = "angle"  # "angle" or "time"
    start_s: float | None = None  # turn window, seconds from the first frame; None = whole recording
    end_s: float | None = None
    centre_fraction: float = 0.6  # central share of width and height used for scoring
    min_valid_fraction: float = 0.15  # candidates with less valid depth in the centre are never chosen
    track_voxel_m: float = 0.03
    anchor_step_deg: float = 5.0
    track_search_deg: float = 10.0
    track_min_fitness: float = 0.3
    track_icp_refine: bool = False  # ICP on top of a texture match: off, its small slides add up (2026-12-07:
    #                                 13-43 deg drift per turn with it on)
    loop_min_deg: float = 330.0  # frames tracked past this are tried against the start of the turn
    loop_stride: int = 3
    loop_min_inliers: int = 50
    loop_start_max_deg: float = 90.0  # late frames are tried against every start frame tracked below this angle
    loop_agree_deg: float = 30.0  # loops whose closure errors span at most this are trusted if all were pruned
    bin_phase: float = 0.0  # angle bins start at bin_phase * bin width (0 <= phase < 1): ensemble members (ensemble.py)
    #                         use different phases to get different, equally valid keyframe sets


def _centre(a: np.ndarray, frac: float) -> np.ndarray:
    h, w = a.shape[:2]
    dh, dw = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    return a[dh:h - dh, dw:w - dw]


def depth_scores(view: RGBDView, p: KeyframeParams) -> tuple[float, float]:
    """(valid_fraction, confidence_fraction) in the central region."""
    d = _centre(view.depth_m, p.centre_fraction)
    valid = np.isfinite(d) & (d > 0)
    vf = float(valid.mean())
    if view.confidence is None:
        return vf, vf
    c = _centre(view.confidence, p.centre_fraction)
    return vf, float((valid & (c >= 2)).mean())


def sharpness(bgr: np.ndarray, centre_fraction: float) -> float:
    import cv2
    g = cv2.cvtColor(_centre(bgr, centre_fraction), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def window_indices(views: list[RGBDView], p: KeyframeParams) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(indices in the turn window, timestamps from the first frame, window start, window end)."""
    if not views:
        raise KeyframeError("no frames")
    if any(v.timestamp_s is None for v in views):
        raise KeyframeError("every frame needs a timestamp")
    t0 = views[0].timestamp_s
    ts = np.array([v.timestamp_s - t0 for v in views])
    lo = 0.0 if p.start_s is None else p.start_s
    hi = float(ts[-1]) if p.end_s is None else p.end_s
    if hi <= lo:
        raise KeyframeError(f"empty turn window: start {lo} s, end {hi} s (recording is {ts[-1]:.1f} s)")
    in_win = np.nonzero((ts >= lo) & (ts <= hi))[0]
    if len(in_win) < p.n_keyframes:
        raise KeyframeError(f"only {len(in_win)} frames in the turn window {lo:.1f}-{hi:.1f} s; "
                            f"{p.n_keyframes} keyframes requested (load more frames per second)")
    return in_win, ts, lo, hi


def frame_scores(views: list[RGBDView], idx, p: KeyframeParams, sharp: dict[int, float] | None):
    """valid_fraction, confidence_fraction, score (arrays over all views; 0 outside idx) and whether RGB was used."""
    vf, cf = np.zeros(len(views)), np.zeros(len(views))
    for i in idx:
        vf[i], cf[i] = depth_scores(views[i], p)
    use_sharp = bool(sharp) and all(int(i) in sharp for i in idx)
    score = cf.copy()
    if use_sharp:
        med = float(np.median([sharp[int(i)] for i in idx]))
        if med > 0:
            for i in idx:
                score[i] *= np.sqrt(min(sharp[int(i)] / med, 2.0))
    return vf, cf, score, use_sharp


def _pick(views, bins_members, vf, cf, score, sharp, use_sharp, p, ts, extra=None):
    chosen, empty, rows = [], [], []
    for b, idx in enumerate(bins_members):
        ok = [i for i in idx if vf[i] >= p.min_valid_fraction]
        if not ok:
            empty.append(b)
            continue
        best = max(ok, key=lambda i: score[i])
        chosen.append(best)
        row = {"bin": b, "view": best, "t_s": round(float(ts[best]), 3), "candidates": len(idx),
               "valid_fraction": round(float(vf[best]), 3), "confidence_fraction": round(float(cf[best]), 3),
               "sharpness": round(sharp[best], 1) if use_sharp else None, "score": round(float(score[best]), 4)}
        if extra is not None:
            row["coarse_angle_deg"] = round(float(extra[best]), 1)
        rows.append(row)
    if len(chosen) < 3:
        raise KeyframeError(f"only {len(chosen)} usable keyframes (valid depth too low in the image centre?)")
    return chosen, empty, rows


def select_keyframes(views: list[RGBDView], p: KeyframeParams | None = None,
                     sharp: dict[int, float] | None = None) -> tuple[list[int], dict]:
    """Time spacing: indices into `views` of the chosen keyframes (time order) and a report."""
    p = p or KeyframeParams()
    in_win, ts, lo, hi = window_indices(views, p)
    vf, cf, score, use_sharp = frame_scores(views, in_win, p, sharp)
    edges = np.linspace(lo, hi, p.n_keyframes + 1)
    members = []
    for b in range(p.n_keyframes):
        last = b == p.n_keyframes - 1
        members.append([int(i) for i in in_win
                        if edges[b] <= ts[i] and (ts[i] < edges[b + 1] or (last and ts[i] <= hi))])
    chosen, empty, rows = _pick(views, members, vf, cf, score, sharp, use_sharp, p, ts)
    return chosen, {"params": asdict(p), "spacing": "time", "window_s": [round(lo, 3), round(hi, 3)],
                    "frames_in_window": int(len(in_win)), "keyframes": len(chosen), "empty_bins": empty,
                    "uses_rgb_sharpness": use_sharp,
                    "spacing_assumption": "even in time over the window (steady turn assumed)", "bins": rows}


def coarse_turn_angles(clouds: list[PartialCloud], p: KeyframeParams | None = None):
    """Track the turn over every cloud: (cumulative angle in deg, signed, NaN where tracking failed; report;
    pose per cloud = 4x4 cloud -> first-cloud floor coords, or None).

    1. Odometry: each frame is registered to the current anchor (RGB-feature start + gated ICP refinement, see
       fuse.register); the anchor moves every anchor_step_deg.
    2. Loop closure: frames tracked past loop_min_deg are registered directly to the start frame whose angle best
       matches (RGB features; at least loop_min_inliers). Measured need (2026-12-07, real recording): chained
       tracking drifted +10 deg over one turn (370 deg) while the last frames matched frame 0 within 1 deg.
    3. Open3D pose graph over all tracked frames (odometry certain, loops uncertain), first frame fixed."""
    from .fuse import _angle, reg
    p = p or KeyframeParams()
    # coarse level point-to-plane, second level coloured ICP when the clouds carry RGB (see fuse.py)
    fp = FuseParams(voxels_m=(p.track_voxel_m, p.track_voxel_m / 2), icp_iters=(30, 20), search_step_deg=5.0)
    pyr = [_pyramid(c, fp) for c in clouds]
    tpyr = [_pyramid(c, fp, as_target=True) for c in clouds]
    n = len(clouds)
    ang = np.full(n, np.nan)
    ang[0] = 0.0
    poses: list[np.ndarray | None] = [np.eye(4)] + [None] * (n - 1)
    odo_edges = []  # (i, anchor, T i->anchor, info)
    anchor, pred, failed, n_feat = 0, 0.0, [], 0
    for i in range(1, n):
        feat = feature_transform(clouds[i].features, clouds[anchor].features, i, anchor)
        r = register(pyr[i], tpyr[anchor], np.eye(4), pred, p.track_search_deg, fp, feat,
                     refine_features=p.track_icp_refine)
        n_feat += r["init"] == "rgb_features"
        if r["fitness"] < p.track_min_fitness:
            failed.append(i)
            continue
        y = yaw_deg(r["T"])  # cloud i -> anchor = -(angle_i - angle_anchor)
        ang[i] = ang[anchor] - y
        poses[i] = poses[anchor] @ r["T"]
        odo_edges.append((i, anchor, r["T"], r["info"]))
        pred = y
        if abs(y) >= p.anchor_step_deg:
            anchor, pred = i, 0.0
    good = np.isfinite(ang)
    chained = float(ang[good][-1])
    sign = 1.0 if chained >= 0 else -1.0
    a = ang * sign

    # loop closure candidates
    loops = []
    start = [j for j in range(n) if good[j] and a[j] <= p.loop_start_max_deg]
    for i in [i for i in range(n) if good[i] and a[i] >= p.loop_min_deg][::p.loop_stride]:
        best = None  # drift is unknown (13-61 deg measured): try every start frame, keep the most inliers
        for j in [q for q in start if q < i][::p.loop_stride]:
            f = feature_transform(clouds[i].features, clouds[j].features, i, j)
            if f is not None and f.ok and f.inliers >= p.loop_min_inliers and (best is None or
                                                                               f.inliers > best[1].inliers):
                best = (j, f)
        if best is None:
            continue
        j, f = best
        base = np.linalg.inv(poses[j]) @ poses[i]  # chained i -> j
        r = register(pyr[i], tpyr[j], base, 0.0, 0.0, fp, f, refine_features=p.track_icp_refine)
        corr = r["T"] @ np.linalg.inv(base)
        loops.append({"source": i, "target": j, "inliers": int(f.inliers), "T": r["T"], "info": r["info"],
                      "closure_error_deg": round(yaw_deg(corr), 2)})

    rep = {"frames": n, "tracking_failed": failed, "chained_total_deg": round(chained, 1),
           "voxel_m": p.track_voxel_m, "anchor_step_deg": p.anchor_step_deg,
           "pairs_started_from_rgb_features": int(n_feat),
           "loop_edges": [{k: v for k, v in lp.items() if k not in ("T", "info")} for lp in loops]}
    if loops:
        ids = [i for i in range(n) if good[i]]
        node = {i: k for k, i in enumerate(ids)}
        chained_poses = {i: poses[i].copy() for i in ids}

        def optimise(loops_uncertain: bool):
            pg = reg.PoseGraph()
            for i in ids:
                pg.nodes.append(reg.PoseGraphNode(chained_poses[i]))
            for i, j, t, info in odo_edges:
                pg.edges.append(reg.PoseGraphEdge(node[i], node[j], t, info, uncertain=False))  # t: i -> j
            for lp in loops:
                pg.edges.append(reg.PoseGraphEdge(node[lp["source"]], node[lp["target"]], lp["T"],
                                                  lp["info"], uncertain=loops_uncertain))
            reg.global_optimization(pg, reg.GlobalOptimizationLevenbergMarquardt(),
                                    reg.GlobalOptimizationConvergenceCriteria(),
                                    reg.GlobalOptimizationOption(max_correspondence_distance=2 * p.track_voxel_m,
                                                                 edge_prune_threshold=0.25, reference_node=0))
            return pg, (sum(1 for e in pg.edges if e.uncertain) if loops_uncertain else len(loops))

        pg, kept = optimise(True)
        errs = [lp["closure_error_deg"] for lp in loops]
        loop_mode = "uncertain (Open3D line process may prune)"
        # A large drift makes the line process prune every loop edge although the loops agree with each other
        # (2026-12-08: 85 deg drift, 15 loops between -75 and -98 deg, all pruned, turn read as 445 deg, stage 5
        # failed). Loops that agree are not false matches: use them as certain edges.
        if kept == 0 and len(loops) >= 2 and max(errs) - min(errs) <= p.loop_agree_deg:
            pg, kept = optimise(False)
            loop_mode = (f"certain (every uncertain loop edge was pruned; the {len(loops)} loops agree within "
                         f"{max(errs) - min(errs):.1f} deg <= {p.loop_agree_deg})")
        for i in ids:
            new = np.asarray(pg.nodes[node[i]].pose).copy()
            d = (-yaw_deg(new) - ang[i] + 180.0) % 360.0 - 180.0  # unwrap against the chained angle
            ang[i] = ang[i] + d
            poses[i] = new
        resid = [_angle(np.linalg.inv(poses[lp["target"]]) @ poses[lp["source"]] @ np.linalg.inv(lp["T"]))
                 for lp in loops]
        rep.update({"loop_edges_kept": int(kept), "loop_mode": loop_mode,
                    "loop_residual_deg_max": round(float(max(resid)), 2),
                    "drift_corrected_deg": round(float(np.median(errs)), 2)})
    else:
        rep["warning"] = "no loop closure: angles are chained only (drift not corrected)"
    rep["coarse_total_deg"] = round(float(ang[good][-1]), 1)
    return ang, rep, poses


def select_keyframes_by_angle(views: list[RGBDView], idx: list[int], angles: np.ndarray,
                              p: KeyframeParams | None = None, sharp: dict[int, float] | None = None,
                              track_report: dict | None = None) -> tuple[list[int], dict]:
    """Angle spacing: `idx` = view indices that were tracked, `angles` = their coarse angles (same order)."""
    p = p or KeyframeParams()
    _, ts, lo, hi = window_indices(views, p)
    vf, cf, score, use_sharp = frame_scores(views, idx, p, sharp)
    ok = np.isfinite(angles)
    if ok.sum() < p.n_keyframes:
        raise KeyframeError(f"turn tracking failed on {int((~ok).sum())} of {len(idx)} frames")
    total = float(angles[ok][-1])
    sign = 1.0 if total >= 0 else -1.0
    a = np.where(ok, angles * sign, np.nan)
    width = 360.0 / p.n_keyframes
    off = (p.bin_phase % 1.0) * width
    if off > 0:  # bins cover [off, off + 360): use the overshoot past 360 if tracked, else wrap the first frames
        if float(np.nanmax(a)) < off + 360.0 - 1e-9:
            a = np.where(a < off, a + 360.0, a)
        a = a - off
    span = min(float(np.nanmax(a)), 360.0)
    nb = int(np.ceil(span / width - 1e-9))
    members = [[] for _ in range(nb)]
    ang_by_view = np.full(len(views), np.nan)
    for i, ai in zip(idx, a):
        if np.isfinite(ai) and 0.0 <= ai < span:
            members[min(int(ai // width), nb - 1)].append(int(i))
            ang_by_view[i] = ai
    chosen, empty, rows = _pick(views, members, vf, cf, score, sharp, use_sharp, p, ts, ang_by_view)
    # bin (angle) order, so stage 5 pairs angular neighbours even if the person turned back briefly
    rep = {"params": asdict(p), "spacing": "angle", "window_s": [round(lo, 3), round(hi, 3)],
           "frames_tracked": len(idx), "coarse_turn_deg": round(abs(total), 1), "bin_width_deg": round(width, 2),
           "bins_spanned": nb, "keyframes": len(chosen), "empty_bins": empty, "uses_rgb_sharpness": use_sharp,
           "bin_offset_deg": round(off, 3), "tracking": track_report or {}, "bins": rows,
           "note": "coarse angles only choose frames; final angles come from stage 5"}
    return chosen, rep

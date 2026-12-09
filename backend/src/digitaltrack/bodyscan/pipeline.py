"""Stages 2-5 on one unpacked Stray Scanner recording -> a run folder (inputs are only read, never written).

<out>/run_<UTC time>/
  run_log.json            command, versions, input checksums, every parameter, every stage report, outputs
  keyframes/kf_NN.ply     stage 4 partial clouds (floor frame, metres, normals)
  fused.ply               stage 5 fused 360-degree cloud (keyframe-0 floor frame, metres, normals)
  fused_by_keyframe.ply   same points, coloured by keyframe (diagnostic: shows doubled surfaces)
"""

from __future__ import annotations

import colorsys
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from ..rgbd.stray import StrayFormatError, imu_gravity_up_camera, iter_rgb_frames, load_stray
from .clouds import CloudParams, make_cloud, save_cloud
from .fuse import FuseParams, fuse
from .keyframes import (KeyframeParams, coarse_turn_angles, select_keyframes, select_keyframes_by_angle, sharpness,
                        window_indices)
from .segment import SegmentationError, SegmentParams, empty_scene_plate, estimate_floor, limit_to_subject, \
    segment_view

PIPELINE_VERSION = "bodyscan-0.1.0 (plan 2026-12-07, stages 2-5)"


@dataclass
class RunParams:
    target_fps: float = 10.0  # frames loaded per second before keyframe selection
    use_rgb: bool = True  # RGB: keyframe sharpness, cloud colours (coloured ICP), texture features (pair starts)
    rgb_width: int = 480
    min_keyframe_share: float = 0.8  # fail if fewer keyframes than this survive segmentation
    keyframes: KeyframeParams = field(default_factory=KeyframeParams)
    segment: SegmentParams = field(default_factory=SegmentParams)
    cloud: CloudParams = field(default_factory=CloudParams)
    fuse: FuseParams = field(default_factory=FuseParams)


class PipelineError(RuntimeError):
    pass


def _sha256(p: Path) -> str | None:
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def up_hint(root: Path, views) -> tuple[np.ndarray, str, dict]:
    """Gravity up in the camera frame: IMU accelerometer, else ARKit pose, else image -y (assumption)."""
    try:
        up, info = imu_gravity_up_camera(root)
        if max(info["std_g"]) < 0.05:
            return up, "imu.csv accelerometer", info
        why = f"imu.csv too noisy for a static device (std_g {info['std_g']})"
    except StrayFormatError as e:
        why = str(e)
    ups = [v.up_camera for v in views if v.up_camera is not None]
    if ups:
        u = np.mean(ups, axis=0)
        return u / np.linalg.norm(u), "odometry.csv ARKit pose", {"imu_unusable": why}
    return np.array([0.0, -1.0, 0.0]), "ASSUMED image -y (no IMU, no pose)", {"imu_unusable": why}


def run_stray(recording: str | Path, out_root: str | Path, *, empty_scene: str | Path | None = None,
              params: RunParams | None = None, argv: list[str] | None = None, progress=print) -> Path:
    p = params or RunParams()
    root = Path(recording)
    t_start = time.time()
    for _ in range(30):  # parallel runs (ensemble members) started in the same second take the next free second
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = Path(out_root) / f"run_{stamp}"
        try:
            (run_dir / "keyframes").mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            time.sleep(1.05)
    else:
        raise PipelineError(f"no free run folder name under {out_root}")
    log: dict = {
        "pipeline": PIPELINE_VERSION, "command": argv or sys.argv, "started_utc": stamp,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "open3d": o3d.__version__},
        "input": {"recording": str(root.resolve()), "empty_scene": str(Path(empty_scene).resolve())
                  if empty_scene else None,
                  "sha256": {n: _sha256(root / n) for n in ("odometry.csv", "imu.csv", "rgb.mp4")}},
        "params": {k: (asdict(v) if hasattr(v, "__dataclass_fields__") else v) for k, v in asdict(p).items()},
        "stages": {}, "outputs": {},
    }

    def save_log(status: str, error: str | None = None) -> None:
        log["status"], log["error"] = status, error
        log["runtime_s"] = round(time.time() - t_start, 1)
        (run_dir / "run_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    try:
        progress(f"loading {root} at ~{p.target_fps} fps")
        rec = load_stray(root, target_fps=p.target_fps)
        views = rec.views
        log["stray"] = rec.info

        in_win, _, _, _ = window_indices(views, p.keyframes)
        wviews = [views[i] for i in in_win]
        by_index = {v.index: v for v in views}

        # stage 3 (floor + person) runs on every frame first: keyframe choice needs the person masks
        up, up_src, up_info = up_hint(root, views)
        floor = estimate_floor(wviews, up, up_src, p.segment)
        plate = None
        if empty_scene:
            bg = load_stray(empty_scene, target_fps=3.0)
            plate = empty_scene_plate(bg.views, p.segment)
            log["empty_scene"] = bg.info
        progress(f"stage 3: floor {floor.camera_height_m:.3f} m below camera (tilt vs {up_src} "
                 f"{floor.report['tilt_vs_hint_deg']} deg); segmenting {len(wviews)} frames")
        subs, failed = [], []
        for v in wviews:
            try:
                subs.append(segment_view(v, floor, p.segment, plate))
            except SegmentationError as e:
                failed.append({"view": v.index, "error": str(e)})
        if len(subs) < max(3, p.min_keyframe_share * len(wviews)):
            raise PipelineError(f"segmentation failed on {len(failed)} of {len(wviews)} frames: {failed[:3]}")
        lim = limit_to_subject(subs, p.segment)
        sub_by_view = {s.view_index: s for s in subs}

        # RGB, one decode pass: sharpness (stage 2), colours (stage 4), texture features in the person mask (stage 5)
        sharp, colour, feats = None, {}, {}
        if p.use_rgb and (root / "rgb.mp4").is_file():
            from ..rgbd.track import TrackParams, extract_features
            tp = TrackParams()
            rw, rh = rec.info["rgb_size"]
            fsize = (tp.feature_width, int(round(tp.feature_width * rh / rw / 2) * 2))
            ssize = (p.rgb_width, int(round(p.rgb_width * rh / rw / 2) * 2))
            dw, dh = rec.info["depth_size"]
            by_frame = {by_index[s.view_index].source["frame"]: s.view_index for s in subs}
            progress(f"decoding {len(by_frame)} RGB frames (sharpness, colour, features)")
            sharp = {}
            sift = cv2.SIFT_create(nfeatures=tp.sift_features, contrastThreshold=tp.sift_contrast)
            for n, img in iter_rgb_frames(root, list(by_frame), fsize):
                vi = by_frame[n]
                sharp[vi] = sharpness(cv2.resize(img, ssize, interpolation=cv2.INTER_AREA), p.keyframes.centre_fraction)
                colour[vi] = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
                v, sb = by_index[vi], sub_by_view[vi]
                k = v.intrinsics
                feats[vi] = extract_features(img, v.depth_m, v.confidence, sb.mask, (k.fx, k.fy, k.cx, k.cy),
                                             floor.floor_from_cam, tp, sift, vi)
            nf = [len(f.points) for f in feats.values()]
            log["rgb"] = {"decoded": len(colour), "of": len(by_frame), "sharpness_size": list(ssize),
                          "feature_size": list(fsize), "colour_size": [dw, dh],
                          "features_3d_median": int(np.median(nf)) if nf else 0,
                          "feature_method": "legacy rgbd.track.extract_features (SIFT in the person mask, lifted by "
                                            "confidence-2 depth)",
                          "alignment": "RGB scaled to the depth image; Stray RGB and depth share the ARKit frame and "
                                       "the scaled intrinsics (assumed pixel-aligned, as rgbd/stray.py)"}

        def cloud_of(sb):
            c = make_cloud(sb, floor, by_index[sb.view_index].timestamp_s, p.cloud, colour.get(sb.view_index))
            c.features = feats.get(sb.view_index)
            return c

        # stage 2
        if p.keyframes.spacing == "angle":
            all_clouds = [cloud_of(sb) for sb in subs]
            progress(f"stage 2: tracking the turn over {len(all_clouds)} frames")
            ang, trk, tposes = coarse_turn_angles(all_clouds, p.keyframes)
            tracked = [c.view_index for c in all_clouds]
            kf_idx, kf_rep = select_keyframes_by_angle(views, tracked, ang, p.keyframes, sharp, trk)
            pose_by_view = dict(zip(tracked, tposes))
            init_poses = [pose_by_view.get(i) for i in kf_idx]
        else:
            init_poses = None
            seg_ok = [vi for vi in sub_by_view]
            kf_idx, kf_rep = select_keyframes([by_index[i] for i in seg_ok], p.keyframes,
                                              {k: sharp[i] for k, i in enumerate(seg_ok)} if sharp else None)
            kf_idx = [seg_ok[k] for k in kf_idx]
        subs = [sub_by_view[i] for i in kf_idx]
        log["stages"]["2_keyframes"] = kf_rep
        log["stages"]["3_segmentation"] = {"up_hint": {"source": up_src, **up_info}, "floor": floor.report,
                                           "empty_scene_plate": plate is not None, "frames_segmented": len(wviews),
                                           "failed_frames": failed, "subject_limit": lim,
                                           "per_keyframe": [{"view": s.view_index, **s.stats} for s in subs]}
        progress(f"stage 2: {len(subs)} keyframes ({kf_rep['spacing']} spacing)")

        # stage 4
        clouds = [cloud_of(sb) for sb in subs]
        for k, c in enumerate(clouds):
            save_cloud(run_dir / "keyframes" / f"kf_{k:02d}.ply", c.cloud)
        log["stages"]["4_clouds"] = {"clouds": len(clouds), "frame": "floor (z up, floor z=0, metres)",
                                     "points": [len(c.cloud.points) for c in clouds],
                                     "view_index": [c.view_index for c in clouds]}

        # stage 5
        res = fuse(clouds, p.fuse, progress=lambda m: progress("stage 5: " + m), init_poses=init_poses)
        log["stages"]["5_fusion"] = res.report
        save_cloud(run_dir / "fused.ply", res.fused)
        diag = o3d.geometry.PointCloud()
        for k, (c, t) in enumerate(zip(clouds, res.poses)):
            q = o3d.geometry.PointCloud(c.cloud).transform(t)
            q.paint_uniform_color(colorsys.hsv_to_rgb(k / len(clouds), 0.8, 0.9))
            diag += q
        save_cloud(run_dir / "fused_by_keyframe.ply", diag.voxel_down_sample(p.fuse.fused_voxel_m))
        log["outputs"] = {"fused": "fused.ply", "fused_by_keyframe": "fused_by_keyframe.ply",
                          "keyframe_clouds": "keyframes/kf_NN.ply",
                          "note": "metres, keyframe-0 floor frame; scale NOT validated (no reference in capture)"}
        save_log(res.report["status"])
        progress(f"stage 5: status {res.report['status']}; " + ", ".join(
            f"{c['name']}={c['value']} ({c['status']})" for c in res.report["checks"]))
    except Exception as e:  # noqa: BLE001  - logged with the run, then re-raised
        save_log("error", f"{type(e).__name__}: {e}")
        raise
    progress(f"run folder: {run_dir}")
    return run_dir


def run_fit(run_dir: str | Path, *, params=None, argv: list[str] | None = None, progress=print) -> Path:
    """Stages 6-7 on a stage-5 run folder (read only) -> <run_dir>/fit_<UTC>/ {fit_log.json, avatar.ply,
    measurements.json}. The keyframe clouds are moved into the keyframe-0 floor frame with the stage-5 poses."""
    import torch

    from .fit import FitParams, fit

    run_dir = Path(run_dir)
    log5 = json.loads((run_dir / "run_log.json").read_text(encoding="utf-8"))
    if log5.get("status") not in ("pass", "warn"):
        raise PipelineError(f"stage-5 run status is {log5.get('status')!r}; fit only pass/warn runs")
    poses = [np.array(t) for t in log5["stages"]["5_fusion"]["poses"]]
    frames = []
    for k, t in enumerate(poses):
        pc = o3d.io.read_point_cloud(str(run_dir / "keyframes" / f"kf_{k:02d}.ply"))
        q = np.asarray(pc.points)
        frames.append(q @ t[:3, :3].T + t[:3, 3])
    p = params or FitParams()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = run_dir / f"fit_{stamp}"
    out.mkdir()
    t0 = time.time()
    log = {"pipeline": PIPELINE_VERSION, "command": argv or sys.argv, "started_utc": stamp,
           "input_run": str(run_dir.resolve()), "input_status": log5["status"],
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "open3d": o3d.__version__,
                        "torch": torch.__version__},
           "frame": "keyframe-0 floor frame (z up, floor z=0, metres); camera above the origin"}
    try:
        import importlib.metadata as md
        log["versions"]["anny"] = md.version("anny")
        from .facing import face_front
        allp = np.concatenate(frames)
        h = float(np.percentile(allp[:, 2], 99.5))
        centre_xy = np.median(allp[(allp[:, 2] > 0.3 * h) & (allp[:, 2] < 0.7 * h)][:, :2], axis=0)
        try:
            log["facing"] = face_front(run_dir, log5, centre_xy)
        except Exception as e:  # noqa: BLE001  (a hint only: the fit runs without it)
            log["facing"] = {"front_deg": None, "reason": f"{type(e).__name__}: {e}"}
        progress(f"stage 6: face front {log['facing'].get('front_deg')} deg "
                 f"({len(log['facing'].get('keyframes_with_face', []))} keyframes with a frontal face)")
        res = fit(frames, (0.0, 0.0), p, log=progress, front_hint_deg=log["facing"].get("front_deg"))
        log["stage_6_fit"] = res["report"]
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(res["vertices"]),
                                         o3d.utility.Vector3iVector(res["faces"]))
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out / "avatar.ply"), mesh)
        names = list(res["bones"])
        np.savez_compressed(out / "fit_state.npz", vertices=res["vertices"], faces=res["faces"],
                            bone_names=np.array(names), bone_heads=np.array([res["bones"][b] for b in names]),
                            bone_heads_rest=np.array([res["bones_rest"][b] for b in names]),
                            group_bone_heads=res["group_bones"],  # (G, B, 3), same bone order as bone_names
                            residual_points=res["residual_points"])
        log["stage_7_measurements"] = "measurements.json"
        log["status"] = "done"
    except Exception as e:  # noqa: BLE001
        log["status"], log["error"] = "error", f"{type(e).__name__}: {e}"
        raise
    finally:
        log["runtime_s"] = round(time.time() - t0, 1)
        (out / "fit_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    measure_fit(out)  # after fit_log.json exists: the quality flags read it
    progress(f"fit folder: {out}")
    return out


def measure_fit(fit_dir: str | Path) -> dict:
    """Stage 7 on a saved fit (fit_state.npz) -> measurements.json. Re-runnable when a definition changes."""
    from .fit import BASE_BONES, load_model
    from .measure import girths, pose_check, posture, segment_volumes, vertex_parts
    fit_dir = Path(fit_dir)
    st = np.load(fit_dir / "fit_state.npz")
    bones = {str(n): h for n, h in zip(st["bone_names"], st["bone_heads"])}
    m = girths(st["vertices"], st["faces"], bones, st["residual_points"])
    parts = vertex_parts(load_model())
    m["volumes"] = segment_volumes(st["vertices"].astype(np.float64), st["faces"], parts)
    groups = ([{str(n): h for n, h in zip(st["bone_names"], gb)} for gb in st["group_bone_heads"]]
              if "group_bone_heads" in st.files else None)  # fits before 2026-12-09: base pose only
    m["pose_check"] = pose_check(bones, st["vertices"].astype(np.float64), parts,
                                 {g: v.get("height_m") for g, v in m["girths"].items()}, group_bones=groups)
    fit_log = (json.loads((fit_dir / "fit_log.json").read_text(encoding="utf-8"))
               if (fit_dir / "fit_log.json").is_file() else {})
    free = tuple(fit_log.get("stage_6_fit", {}).get("pose_bones", BASE_BONES))  # fits before 0.3: BASE_BONES
    rest = ({str(n): h for n, h in zip(st["bone_names"], st["bone_heads_rest"])}
            if "bone_heads_rest" in st.files else None)
    m["posture"] = posture(bones, free, rest)
    m["fit"] = fit_dir.name
    add_quality_flags(m, json.loads((fit_dir.parent / "run_log.json").read_text(encoding="utf-8")),
                      json.loads((fit_dir / "fit_log.json").read_text(encoding="utf-8"))
                      if (fit_dir / "fit_log.json").is_file() else None)
    (fit_dir / "measurements.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


QUALITY_THRESHOLDS = {  # PROVISIONAL (2026-12-07): set from two real recordings, not from a validation study
    "split_half_p95_mm": 15.0, "support_residual_median_mm": 10.0, "heading_loss_margin": 0.02,
    "extent_mm": 30.0}


def _heading_tie(starts: list[dict], margin: float) -> bool:
    """True if a start whose front differs by > 60 deg from the best start's front is within `margin` in loss.
    Starts that converge to the same front are one answer, not a tie (2026-12-08: starts 0 and 3 on 12-01 both
    ended within 13 deg of the face direction, which the old check flagged as ambiguous). Logs without
    front_deg_after_warmup (fit < 0.5) use the old rule: best two losses within the margin."""
    if len(starts) < 2:
        return False
    best = min(starts, key=lambda st: st["loss"])
    if "front_deg_after_warmup" not in best:
        ls = sorted(st["loss"] for st in starts)
        return (ls[1] - ls[0]) / ls[0] < margin
    def off(a, b):
        return abs((a - b + 180) % 360 - 180)
    rivals = [st["loss"] for st in starts
              if off(st["front_deg_after_warmup"], best["front_deg_after_warmup"]) > 60]
    return bool(rivals) and (min(rivals) - best["loss"]) / best["loss"] < margin


def add_quality_flags(m: dict, run_log: dict, fit_log: dict | None) -> None:
    """Attach flags and a reliability to each girth, the volumes and the posture: 'ok' only with no flag beyond the
    scale flag. In place."""
    th = QUALITY_THRESHOLDS
    scan_flags = ["scale not validated (no known-size reference in the capture)"]
    f5 = run_log["stages"]["5_fusion"]
    sp = f5["split_half"]["p95_mm"]
    if sp > th["split_half_p95_mm"]:
        scan_flags.append(f"scan has doubled surfaces: split-half P95 {sp} mm > {th['split_half_p95_mm']} mm")
    if f5.get("status") == "fail" or run_log.get("status") == "fail":
        scan_flags.append("stage 5 failed")
    if fit_log and "stage_6_fit" in fit_log:
        losses = sorted(st["loss"] for st in fit_log["stage_6_fit"]["heading_starts"])
        hd = fit_log["stage_6_fit"].get("heading", {})
        ex = fit_log["stage_6_fit"].get("extent_check_mm")
        if ex:
            if abs(ex["fitted_top_minus_scan_top"]) > th["extent_mm"]:
                scan_flags.append(f"fitted top {ex['fitted_top_minus_scan_top']} mm from the scan top")
            if abs(ex["fitted_lowest_point"]) > th["extent_mm"]:
                scan_flags.append(f"fitted feet {ex['fitted_lowest_point']} mm from the floor")
        if hd.get("source", "").startswith("face"):
            if hd.get("fitted_front_off_face_deg", 0) > 60:
                scan_flags.append(f"fitted front {hd['fitted_front_off_face_deg']} deg from the face direction")
        elif "NO start agrees" in hd.get("source", ""):
            scan_flags.append("heading disagrees with the face direction (front/back may be swapped)")
        elif _heading_tie(fit_log["stage_6_fit"]["heading_starts"], th["heading_loss_margin"]):
            scan_flags.append(f"body heading ambiguous: best two starts within {th['heading_loss_margin']:.0%} "
                              "in loss (front/back or left/right may be swapped)")
    for g in m["girths"].values():
        flags = list(scan_flags)
        sup = g.get("support") or {}
        if sup.get("residual_median_mm") is not None and sup["residual_median_mm"] > th["support_residual_median_mm"]:
            flags.append(f"weak support at this height: scan-to-body residual median {sup['residual_median_mm']} mm")
        if g.get("value_m") is None:
            flags.append("not computed")
        g["flags"] = flags
    pose =(m.get("pose_check") or {}).get("effects", {})  # not A-pose: only the measurements it affects
    for name, g in m["girths"].items():
        flags = g["flags"] = g["flags"] + [f"pose: {f}" for f in pose.get(name, [])]
        g["reliability"] = "ok" if len(flags) == 1 else "not reliable"  # the scale flag alone still allows ok
    if "volumes" in m:
        m["volumes"]["flags"] = list(scan_flags) + [f"pose: {f}" for f in pose.get("volumes", [])]
        m["volumes"]["reliability"] = "ok" if len(m["volumes"]["flags"]) == 1 else "not reliable"
    if "posture" in m:  # angles do not depend on scale; a front/back or left/right swap flips their signs
        pf = [f for f in scan_flags if not f.startswith("scale")] + [f"pose: {f}" for f in pose.get("posture", [])]
        m["posture"]["flags"] = pf
        m["posture"]["reliability"] = "ok" if not pf else "not reliable"
    m["quality_thresholds"] = {**th, "status": "provisional, from two real recordings; not validated"}

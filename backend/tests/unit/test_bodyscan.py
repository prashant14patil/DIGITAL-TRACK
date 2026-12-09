"""Stages 2-5 of the 2026-12-07 plan (digitaltrack.bodyscan) on SYNTHETIC scenes with exactly known poses.

Synthetic results say nothing about real iPad accuracy; they check that the code recovers known geometry.
"""

from __future__ import annotations

import numpy as np
import open3d as o3d
import pytest

from digitaltrack.bodyscan.clouds import make_cloud
from digitaltrack.bodyscan.fuse import FuseParams, fuse, yaw_deg
from digitaltrack.bodyscan.keyframes import KeyframeError, KeyframeParams, select_keyframes
from digitaltrack.bodyscan.segment import (SegmentationError, SegmentParams, empty_scene_plate, estimate_floor,
                                           limit_to_subject, segment_view)
from digitaltrack.rgbd.views import Intrinsics
from digitaltrack.rgbd.views import RGBDView
from support.rgbd_scene import SceneConfig, invert, make_sequence, object_mesh

UP_HINT_IMAGE = np.array([0.0, -1.0, 0.0])


def _true_up_cam(seq) -> np.ndarray:
    return seq.camera_from_floor[:3, :3] @ np.array([0.0, 0.0, 1.0])


@pytest.fixture(scope="module")
def turn36():
    cfg = SceneConfig(n_stops=36, step_deg=10.0, step_jitter_deg=1.5, shift_sigma_m=0.005, noise_sigma_m=0.002,
                      seed=3)
    return make_sequence(cfg)


# ---------------------------------------------------------------- stage 2

def _flat_views(n=100, fps=10.0, best_every=None, conf_level=1):
    k = Intrinsics(100.0, 100.0, 31.5, 23.5, 64, 48)
    out = []
    for i in range(n):
        conf = np.full((48, 64), conf_level, np.uint8)
        if best_every and i % best_every == 3:
            conf[:] = 2
        out.append(RGBDView(i, np.full((48, 64), 1.5, np.float32), k, conf, timestamp_s=i / fps))
    return out


def test_keyframes_one_per_time_bin_and_best_confidence():
    views = _flat_views(100, best_every=10)  # 10 s, frames 3, 13, 23 ... have full confidence
    idx, rep = select_keyframes(views, KeyframeParams(n_keyframes=10))
    assert idx == [3, 13, 23, 33, 43, 53, 63, 73, 83, 93]
    assert rep["keyframes"] == 10 and rep["empty_bins"] == [] and not rep["uses_rgb_sharpness"]


def test_keyframes_sharpness_breaks_ties():
    views = _flat_views(20, conf_level=2)
    sharp = {i: (100.0 if i % 5 == 2 else 10.0) for i in range(20)}
    idx, rep = select_keyframes(views, KeyframeParams(n_keyframes=4), sharp)
    assert idx == [2, 7, 12, 17] and rep["uses_rgb_sharpness"]


def test_keyframes_window_and_errors():
    views = _flat_views(100)
    idx, rep = select_keyframes(views, KeyframeParams(n_keyframes=5, start_s=2.0, end_s=4.0))
    assert all(2.0 <= views[i].timestamp_s <= 4.0 for i in idx) and rep["window_s"] == [2.0, 4.0]
    with pytest.raises(KeyframeError, match="only 21 frames"):
        select_keyframes(views, KeyframeParams(n_keyframes=36, start_s=2.0, end_s=4.0))
    with pytest.raises(KeyframeError, match="empty turn window"):
        select_keyframes(views, KeyframeParams(start_s=5.0, end_s=4.0))


# ---------------------------------------------------------------- stage 3

@pytest.mark.parametrize("hint", ["true", "image"])
def test_floor_matches_truth(turn36, hint):
    up = _true_up_cam(turn36) if hint == "true" else UP_HINT_IMAGE
    fl = estimate_floor(turn36.views, up, hint)
    n_true = _true_up_cam(turn36)
    assert np.degrees(np.arccos(np.clip(fl.normal_cam @ n_true, -1, 1))) < 0.5
    assert abs(fl.camera_height_m - turn36.config.camera_height_m) < 0.01


def test_floor_missing_is_an_error(turn36):
    with pytest.raises(SegmentationError, match="no floor plane"):
        estimate_floor(turn36.views, np.array([1.0, 0.0, 0.0]), "wrong hint")  # nothing is horizontal-left


def _truth_distance(points_floor_est, fl, seq, stop) -> np.ndarray:
    """Distance of estimated floor-frame points to the true object surface at `stop` (metres)."""
    cam_pts = (points_floor_est - fl.floor_from_cam[:3, 3]) @ fl.floor_from_cam[:3, :3]  # inverse rigid
    true_floor = cam_pts @ invert(seq.camera_from_floor)[:3, :3].T + invert(seq.camera_from_floor)[:3, 3]
    m = o3d.geometry.TriangleMesh(object_mesh(seq.config)).transform(seq.floor_from_body[stop])
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    return sc.compute_distance(o3d.core.Tensor(true_floor.astype(np.float32))).numpy()


@pytest.mark.parametrize("use_plate", [False, True])
def test_segmentation_keeps_only_the_object(turn36, use_plate):
    fl = estimate_floor(turn36.views, _true_up_cam(turn36), "truth")
    plate = empty_scene_plate(turn36.background_views) if use_plate else None
    subs = [segment_view(turn36.views[s], fl, plate=plate) for s in (0, 9, 18, 27)]
    limit_to_subject(subs)
    for s, sub in zip((0, 9, 18, 27), subs):
        d = _truth_distance(sub.points_floor, fl, turn36, s)
        assert len(d) > 1500
        assert np.percentile(d, 99) < 0.012  # 2 mm noise; no wall or floor points
        assert sub.mask.sum() == len(sub.points_floor)


# ---------------------------------------------------------------- stages 4 + 5

@pytest.fixture(scope="module")
def fused36(turn36):
    fl = estimate_floor(turn36.views, _true_up_cam(turn36), "truth")
    subs = [segment_view(v, fl) for v in turn36.views]
    limit_to_subject(subs)
    clouds = [make_cloud(s, fl, v.timestamp_s) for s, v in zip(subs, turn36.views)]
    return fl, clouds, fuse(clouds, FuseParams())


def test_fusion_recovers_turn_angles(turn36, fused36):
    _, _, res = fused36
    th = np.array(turn36.truth["theta_deg"])
    est = np.array([yaw_deg(np.linalg.inv(p)) for p in res.poses])  # keyframe-0 -> keyframe-k rotation
    err = (est - (th - th[0]) + 180) % 360 - 180
    assert np.abs(err).max() < 1.0, err
    r = res.report
    assert r["status"] in ("pass", "warn")
    names = {c["name"]: c for c in r["checks"]}
    assert names["loop_closure"]["status"] == "pass"
    assert names["total_turn_deg"]["status"] == "pass"
    assert names["max_angular_gap_deg"]["status"] == "pass"
    assert r["turn_direction"].startswith("counter-clockwise")


def test_fused_cloud_lies_on_true_surface(turn36, fused36):
    fl, _, res = fused36
    d = _truth_distance(np.asarray(res.fused.points), fl, turn36, 0)
    assert np.median(d) < 0.003 and np.percentile(d, 95) < 0.008
    assert res.report["split_half"]["p95_mm"] < 10
    assert res.fused.has_normals()


def test_fusion_flags_half_turn(turn36):
    fl = estimate_floor(turn36.views, _true_up_cam(turn36), "truth")
    half = turn36.views[:18]  # 0..170 degrees only
    subs = [segment_view(v, fl) for v in half]
    clouds = [make_cloud(s, fl, v.timestamp_s) for s, v in zip(subs, half)]
    res = fuse(clouds)
    names = {c["name"]: c for c in res.report["checks"]}
    assert names["total_turn_deg"]["status"] == "fail"
    assert names["loop_closure"]["status"] == "fail"
    assert res.report["status"] == "fail"


def test_plane_ransac_is_repeatable_and_finds_the_plane():
    from digitaltrack.bodyscan.segment import plane_ransac
    g = np.random.default_rng(3)
    floor = np.c_[g.uniform(-2, 2, (4000, 2)), g.normal(0, 0.003, 4000)]  # z = 0 plane
    wall = np.c_[g.uniform(-2, 2, 6000), np.full(6000, 1.5), g.uniform(0, 2, 6000)]  # bigger plane y = 1.5
    clutter = g.uniform(-2, 2, (1500, 3))
    pts = np.concatenate([floor, wall, clutter])
    r1 = plane_ransac(pts, 0.02, 500, np.random.default_rng(0))
    r2 = plane_ransac(pts, 0.02, 500, np.random.default_rng(0))
    assert np.array_equal(r1[2], r2[2]) and np.allclose(r1[0], r2[0])
    n, d, inl = r1
    assert abs(abs(n[1]) - 1) < 1e-3 and abs(abs(d) - 1.5) < 0.01  # largest plane first
    assert len(inl) >= 6000


def test_angle_bins_shift_with_bin_phase():
    from digitaltrack.bodyscan.keyframes import select_keyframes_by_angle
    views = _flat_views(400, conf_level=2)
    idx = list(range(400))
    ang = np.linspace(0.0, 399.0, 400)  # 1 deg per frame, overshoot to 399 deg
    sharp = {i: float(i % 7) for i in idx}  # best frame differs inside each bin
    p0 = KeyframeParams(n_keyframes=8)
    k0, r0 = select_keyframes_by_angle(views, idx, ang, p0, sharp)
    k5, r5 = select_keyframes_by_angle(views, idx, ang, KeyframeParams(n_keyframes=8, bin_phase=0.5), sharp)
    assert len(k0) == len(k5) == 8 and r0["bin_offset_deg"] == 0 and r5["bin_offset_deg"] == 22.5
    assert all(0 <= ang[i] < 360 for i in k0)
    assert all(22.5 <= ang[i] < 382.5 for i in k5)  # uses the overshoot past 360
    assert set(k0) != set(k5)
    # without overshoot, the first frames wrap to the end of the turn
    k5w, _ = select_keyframes_by_angle(views[:360], idx[:360], ang[:360], KeyframeParams(n_keyframes=8, bin_phase=0.5),
                                       {i: sharp[i] for i in idx[:360]})
    assert len(k5w) == 8 and any(ang[i] < 22.5 for i in k5w)

"""Bounded per-view ICP pose refinement (rgbd.refine_poses) on SYNTHETIC self-rotation scenes with known poses.

Bounds are regression bounds on the virtual sensor, NOT accuracy claims for real iPad depth.
"""

from __future__ import annotations

import numpy as np
import pytest

from digitaltrack.geometry.transforms import invert, transform_points
from digitaltrack.reconstruction.tsdf import TSDFParams
from digitaltrack.rgbd.consistency import pixel_residuals
from digitaltrack.rgbd.fuse import fuse_views
from digitaltrack.rgbd.refine_poses import PoseRefineParams, refine_poses
from digitaltrack.rgbd.segment import SegmentParams, background_plate, estimate_floor, make_floor_frame, segment_subject
from digitaltrack.synthetic.rgbd_scene import SceneConfig, make_sequence, object_mesh

TSDF = TSDFParams(voxel_length_m=0.004, sdf_trunc_m=0.015, depth_trunc_m=4.0)


def _rz(deg):
    a = np.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return m


@pytest.fixture(scope="module")
def scene():
    seq = make_sequence(SceneConfig(n_stops=24, noise_sigma_m=0.002, seed=1))
    p = SegmentParams()
    floor = estimate_floor(seq.background_views, p, source="background_views")
    f = make_floor_frame(floor, np.array([0.0, 0.0, 1.4]))
    plate = background_plate(seq.background_views, p)
    masks = [segment_subject(v, f, p, plate).mask for v in seq.views]
    g = f @ seq.camera_from_floor
    body_from_obj = g @ seq.floor_from_body[0]
    truth = [invert(f) @ g @ seq.floor_from_body[k] @ invert(seq.floor_from_body[0]) @ invert(g)
             for k in range(len(seq.views))]
    obj = object_mesh(seq.config).transform(body_from_obj)
    return seq, masks, truth, obj


def _perturb(truth, rot_sd, trans_sd, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k, t in enumerate(truth):
        if k == 0:
            out.append(t)
            continue
        d = _rz(rng.normal(0, rot_sd))
        d[:2, 3] = rng.normal(0, trans_sd, 2)
        out.append(t @ invert(d))
    return out


def _pose_err(est, truth, obj):
    """Per view: rotation error (deg) and RMS displacement (m) of the object surface placed by est vs truth."""
    x = np.asarray(obj.sample_points_uniformly(5000).points)
    rot, tr = [], []
    for e, t in zip(est, truth):
        d = invert(e) @ t  # true body point -> where the estimated pose puts the same observation
        rot.append(np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))))
        tr.append(np.sqrt(np.mean(np.sum((transform_points(d, x) - x) ** 2, axis=1))))
    return np.array(rot), np.array(tr)


def _surface_err(mesh, truth_mesh):
    pts = np.asarray(mesh.sample_points_uniformly(40000).points)
    return float(np.percentile(pixel_residuals(truth_mesh, pts), 95))


def test_exact_poses_are_left_in_place(scene):
    """No self-reinforcing bias: with the true poses the correction is ~0 and the fused surface is unchanged.
    (Version 0.1 aligned views to the TSDF mesh, whose outward silhouette bias inflated the object every round.)"""
    seq, masks, truth, obj = scene
    out, info = refine_poses(seq.views, masks, truth, PoseRefineParams(iterations=2))
    assert info["rejected"] == 0
    assert info["surface_shift_p95_mm_p50_p95"][1] < 1.0  # mm
    fuse = lambda P: fuse_views(seq.views, masks, P, TSDF)[0]  # noqa: E731
    assert abs(_surface_err(fuse(out), obj) - _surface_err(fuse(truth), obj)) < 0.0003


def test_refinement_reduces_relative_rotation_error(scene):
    seq, masks, truth, obj = scene
    noisy = _perturb(truth, rot_sd=1.0, trans_sd=0.006)
    refined, info = refine_poses(seq.views, masks, noisy, PoseRefineParams(iterations=2))
    r0, t0 = _pose_err(noisy, truth, obj)
    r1, t1 = _pose_err(refined, truth, obj)
    assert info["rejected"] == 0 and info["accepted"] == len(seq.views)
    assert np.median(r1) < 0.5 * np.median(r0)
    assert np.median(t1) < np.median(t0)
    fuse = lambda P: fuse_views(seq.views, masks, P, TSDF)[0]  # noqa: E731
    assert _surface_err(fuse(refined), obj) <= _surface_err(fuse(noisy), obj) + 0.0003  # never worse in P95


def test_large_corrections_are_rejected_and_keep_the_graph_pose(scene):
    seq, masks, truth, _ = scene
    bad = list(truth)
    bad[5] = truth[5] @ invert(_rz(8.0))  # far outside the small-residual bound
    out, info = refine_poses(seq.views, masks, bad, PoseRefineParams(iterations=1))
    rec = info["per_view"][5]
    assert rec["status"] == "rejected" and "bound" in rec["reason"]
    assert np.allclose(out[5], bad[5])
    assert info["rejected"] >= 1


def test_refinement_is_rigid_and_never_changes_depth(scene):
    seq, masks, truth, _ = scene
    noisy = _perturb(truth, 0.5, 0.003, seed=3)
    before = [v.depth_m.copy() for v in seq.views]
    out, _ = refine_poses(seq.views, masks, noisy, PoseRefineParams(iterations=1))
    for v, d in zip(seq.views, before):
        assert np.array_equal(v.depth_m, d)
    for t in out:  # proper rigid transforms
        r = t[:3, :3]
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-6) and abs(np.linalg.det(r) - 1) < 1e-6
        assert np.allclose(t[3], [0, 0, 0, 1])
    # distances between points of one view are unchanged by its correction (rigid)
    p = transform_points(invert(out[3]), np.array([[0, 0, 1.0], [0.1, 0, 1.2]]))
    assert abs(np.linalg.norm(p[0] - p[1]) - np.linalg.norm([0.1, 0, 0.2])) < 1e-9

"""quality.surface_confidence on SYNTHETIC self-rotation scenes with known poses (virtual sensor; regression bounds)."""

from __future__ import annotations

import numpy as np
import pytest

from digitaltrack.geometry.transforms import invert, transform_points
from digitaltrack.quality.surface_confidence import (ConfidenceParams, angular_consistency, classify,
                                                     vertex_evidence, _boundary_distance)
from digitaltrack.reconstruction.tsdf import TSDFParams
from digitaltrack.rgbd.fuse import fuse_views
from digitaltrack.rgbd.segment import SegmentParams, background_plate, estimate_floor, make_floor_frame, segment_subject
from digitaltrack.rgbd.views import backproject
from digitaltrack.synthetic.rgbd_scene import SceneConfig, make_sequence


@pytest.fixture(scope="module")
def fused():
    seq = make_sequence(SceneConfig(n_stops=24, noise_sigma_m=0.002, seed=2))
    p = SegmentParams()
    floor = estimate_floor(seq.background_views, p, source="background_views")
    f = make_floor_frame(floor, np.array([0.0, 0.0, 1.4]))
    plate = background_plate(seq.background_views, p)
    masks = [segment_subject(v, f, p, plate).mask for v in seq.views]
    g = f @ seq.camera_from_floor
    poses = [invert(f) @ g @ seq.floor_from_body[k] @ invert(seq.floor_from_body[0]) @ invert(g)
             for k in range(len(seq.views))]
    mesh, pts, _ = fuse_views(seq.views, masks, poses, TSDFParams(voxel_length_m=0.004, sdf_trunc_m=0.015,
                                                                  depth_trunc_m=4.0))
    return seq, masks, poses, mesh, pts


def test_true_poses_give_mostly_observed_surface(fused):
    seq, masks, poses, mesh, _ = fused
    p = ConfidenceParams(view_stride=1)
    ev = vertex_evidence(mesh, seq.views, masks, poses, p)
    cls = classify(ev, _boundary_distance(mesh), p)
    assert np.mean(cls == 0) > 0.7  # a box seen from all sides: most of the surface green
    assert np.median(ev["support"]) >= 3
    assert np.nanmedian(ev["spread_m"]) < 0.004


def test_classes_follow_the_rules():
    p = ConfidenceParams()
    ev = {"support": np.array([5, 5, 1, 0, 5]), "spread_m": np.array([0.002, 0.01, 0.002, np.nan, 0.002])}
    bd = np.array([1.0, 1.0, 1.0, 1.0, 0.005])  # last vertex sits on a hole rim
    cls = classify(ev, bd, p, estimated=np.array([False, False, False, False, False]))
    assert cls.tolist() == [0, 1, 1, 2, 1]
    assert classify(ev, bd, p, estimated=np.array([True, False, False, False, False]))[0] == 2  # estimated = red


def test_angular_consistency_flags_one_offset_side(fused):
    """Views of one side placed 8 mm too far out (e.g. a pose or depth bias for that side) must be flagged; the
    correctly placed views must not."""
    seq, masks, poses, mesh, _ = fused
    p = ConfidenceParams()
    front = invert(poses[0])[:2, 3]
    dirs, pts = [], []
    for k, (v, m, t) in enumerate(zip(seq.views, masks, poses)):
        d = invert(t)[:3, :3] @ np.array([0.0, 0.0, 1.0])
        q = transform_points(invert(t), backproject(v, m))
        if k in (0, 1):  # the first views see the front: push their surface towards the camera (outside)
            q = q - 0.008 * d
        dirs.append(d)
        pts.append(q)
    ac = angular_consistency(mesh, pts, dirs, front, p)
    rows = {r["sector"]: r for r in ac["sectors"]}
    assert rows["front"]["status"] == "warn" and rows["front"]["median_signed_residual_m"] > 0.004
    assert "front" in ac["biased_sectors"]
    assert all(rows[s]["status"] != "warn" for s in ("back", "left", "right"))

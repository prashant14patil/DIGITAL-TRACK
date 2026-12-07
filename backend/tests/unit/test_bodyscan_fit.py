"""Stages 6-7 (digitaltrack.bodyscan.fit / measure) on a SYNTHETIC Anny body with known shape and pose.

Checks that the fitter recovers a body the model can represent, seen as partial views from a turning camera, and
that the girth definitions give the same values on the fit as on the truth. Says nothing about real accuracy.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("anny")

from digitaltrack.bodyscan.fit import AnnyBody, FitParams, fit, load_model  # noqa: E402
from digitaltrack.bodyscan.measure import girths  # noqa: E402


@pytest.fixture(scope="module")
def truth():
    p = FitParams(groups=1)
    model = load_model()
    body = AnnyBody(model, p)
    th = body.init_theta(1, yaw0=math.radians(-90) - body.front_yaw_rest, t0=(0.0, 1.8))  # faces the camera at (0,0)
    with torch.no_grad():
        th["pheno"][:] = torch.tensor([0.4, 0.3, -0.5, 0.8, 0.2, 0.1])  # sigmoid space
        th["base_rot"][0] = torch.tensor([0.0, 0.0, 0.35])  # arms a little away from the torso
        th["base_rot"][1] = torch.tensor([0.0, 0.0, -0.35])
        v, b, _, _ = body.build(th, with_groups=False)
    v, b = v[0].numpy().astype(np.float64), b[0].numpy()
    faces = body.faces.numpy()
    bones = {n: b[i] for i, n in enumerate(body.labels)}
    return model, v, faces, bones


def _views(v, faces, n_views=24, per_view=1500, seed=0):
    """Partial point sets: surface samples whose normal faces a camera turning round the body (2 mm noise)."""
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(faces))
    m.compute_vertex_normals()
    pc = m.sample_points_uniformly(60000, use_triangle_normal=True)
    pts, nrm = np.asarray(pc.points), np.asarray(pc.normals)
    centre = np.median(pts, axis=0)
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_views):
        a = 2 * math.pi * k / n_views
        cam = centre + 1.8 * np.array([math.cos(a), math.sin(a), 0.0])
        d = cam - pts
        vis = np.nonzero((nrm * d).sum(1) / np.linalg.norm(d, axis=1) > 0.2)[0]
        q = pts[rng.choice(vis, per_view, replace=False)]
        out.append(q + rng.normal(0, 0.002, q.shape))
    return out


def test_girths_on_truth_body(truth):
    _, v, faces, bones = truth
    g = girths(v, faces, bones)["girths"]
    for name in ("waist", "hip", "chest"):
        assert g[name]["value_m"] is not None, (name, g[name])
        assert 0.5 < g[name]["value_m"] < 1.6
    assert g["chest"]["polygons_in_slice"] >= 3  # arms separate from the torso loop
    assert g["hip"]["height_m"] < g["waist"]["height_m"] < g["chest"]["height_m"]


def test_fit_recovers_known_body(truth):
    model, v, faces, bones = truth
    frames = _views(v, faces)
    p = FitParams(groups=3, iters=300, warmup_iters=40, points_per_frame=500)
    res = fit(frames, (0.0, 0.0), p, model=model, log=lambda m: None)
    r = res["report"]
    assert r["residual_scan_to_body_mm"]["median"] < 3.0, r["residual_scan_to_body_mm"]
    assert r["chosen_start"] == 0  # faces the camera, as built
    gt = girths(v, faces, bones)["girths"]
    gf = girths(res["vertices"], res["faces"], res["bones"])["girths"]
    for name in ("waist", "hip", "chest"):
        assert abs(gf[name]["value_m"] - gt[name]["value_m"]) < 0.010, (name, gf[name], gt[name])


def test_quality_flags():
    from digitaltrack.bodyscan.pipeline import add_quality_flags

    def m():
        return {"girths": {"waist": {"value_m": 0.9, "support": {"residual_median_mm": 4.0}},
                           "hip": {"value_m": 1.0, "support": {"residual_median_mm": 14.0}},
                           "chest": {"value_m": None, "support": None}}}
    run = {"status": "warn", "stages": {"5_fusion": {"status": "warn", "split_half": {"p95_mm": 12.0}}}}
    fit_ok = {"stage_6_fit": {"heading_starts": [{"loss": 0.030}, {"loss": 0.040}]}}
    a = m()
    add_quality_flags(a, run, fit_ok)
    g = a["girths"]
    assert g["waist"]["reliability"] == "ok" and g["waist"]["flags"][0].startswith("scale not validated")
    assert g["hip"]["reliability"] == "not reliable" and "weak support" in g["hip"]["flags"][-1]
    assert g["chest"]["reliability"] == "not reliable"
    doubled = {"status": "warn", "stages": {"5_fusion": {"status": "warn", "split_half": {"p95_mm": 24.0}}}}
    tied = {"stage_6_fit": {"heading_starts": [{"loss": 0.0300}, {"loss": 0.0303}]}}
    b = m()
    add_quality_flags(b, doubled, tied)
    fl = b["girths"]["waist"]["flags"]
    assert b["girths"]["waist"]["reliability"] == "not reliable"
    assert any("doubled" in f for f in fl) and any("heading ambiguous" in f for f in fl)


def test_segment_volumes_sphere():
    """Known geometry: a sphere cut in two by a part label must give two halves that sum to the whole."""
    import trimesh

    from digitaltrack.bodyscan.measure import PARTS, segment_volumes
    s = trimesh.creation.icosphere(subdivisions=4, radius=0.1)
    part = np.where(s.vertices[:, 0] > 0, PARTS.index("left_arm"), PARTS.index("trunk"))
    r = segment_volumes(np.asarray(s.vertices), np.asarray(s.faces), part)
    assert abs(r["sum_check_ml"]) < 1e-3
    assert abs(r["total_l"] - 4 / 3 * math.pi * 0.1 ** 3 * 1000) < 0.01  # icosphere is just inside the sphere
    a, t = r["parts"]["left_arm"]["value_l"], r["parts"]["trunk"]["value_l"]
    assert abs(a - t) < 0.05 * r["total_l"] and r["parts"]["head"]["value_l"] == 0


def test_volumes_on_truth_body(truth):
    from digitaltrack.bodyscan.measure import segment_volumes, vertex_parts
    model, v, faces, _ = truth
    r = segment_volumes(v, faces, vertex_parts(model))
    p = r["parts"]
    assert abs(r["sum_check_ml"]) < 1.0
    assert all(p[k]["value_l"] > 0 for k in p)
    assert abs(p["left_leg"]["value_l"] - p["right_leg"]["value_l"]) < 0.03 * p["left_leg"]["value_l"]
    assert p["trunk"]["cut_loops"] == 5  # neck, two arms, two legs
    assert 40 < r["total_l"] < 140


def test_posture_known_joints():
    from digitaltrack.bodyscan.measure import posture
    # facing +y (eyes in front of the neck), so the person's right is +x
    b = {"eye.L": [-0.03, 0.10, 1.62], "eye.R": [0.03, 0.10, 1.62], "neck01": [0.0, 0.0, 1.50],
         "shoulder01.L": [-0.18, 0.0, 1.42], "shoulder01.R": [0.18, 0.0, 1.40],
         "upperleg01.L": [-0.09, 0.0, 0.90], "upperleg01.R": [0.09, 0.0, 0.90],
         "head": [0.0, 0.05, 1.60]}
    p = posture(b, ("neck01",))["indicators"]
    assert p["shoulder_height_difference_cm"]["value"] == 2.0  # left higher
    assert p["head_forward_cm"]["value"] == 5.0
    assert p["trunk_side_lean_deg"]["value"] == 0.0
    assert p["head_forward_angle_deg"]["value"] > 0
    b["head"] = [0.05, 0.0, 1.60]
    assert posture(b, ())["indicators"]["head_side_tilt_deg"]["value"] > 0  # towards the right

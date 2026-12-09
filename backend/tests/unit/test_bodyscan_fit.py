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
    # facing +y (eyes in front of the neck), so the person's right is +x and the left side is -x
    b = {"eye.L": [-0.03, 0.10, 1.62], "eye.R": [0.03, 0.10, 1.62], "neck01": [0.0, 0.0, 1.50],
         "shoulder01.L": [-0.18, 0.0, 1.42], "shoulder01.R": [0.18, 0.0, 1.40],
         "upperleg01.L": [-0.09, 0.0, 0.91], "upperleg01.R": [0.09, 0.0, 0.90],
         "lowerleg01.L": [-0.13, 0.0, 0.50], "lowerleg01.R": [0.09, 0.0, 0.50],  # left knee out, right straight
         "foot.L": [-0.09, 0.0, 0.08], "foot.R": [0.09, 0.0, 0.08],
         "root": [0.0, 0.0, 0.95], "spine04": [0.0, 0.0, 1.00], "head": [0.0, 0.05, 1.60]}
    rest = {**b, "head": [0.0, 0.0, 1.60]}
    free = ("spine03", "neck01", "root", "lowerleg01.L", "lowerleg01.R", "clavicle.L", "clavicle.R")
    r = posture(b, free, rest)
    p = r["indicators"]
    assert p["shoulder_height_difference_cm"]["value"] == 2.0  # left higher
    assert p["head_forward_cm"]["value"] == 5.0 and p["head_forward_cm"]["change_from_rest"] == 5.0
    assert p["trunk_side_lean_deg"]["value"] == 0.0 and p["head_forward_angle_deg"]["value"] > 0
    assert p["pelvis_side_tilt_deg"]["value"] == pytest.approx(3.2, abs=0.1)  # 1 cm over 18 cm
    assert p["knee_angle_left_deg"]["value"] > 5 and p["knee_angle_right_deg"]["value"] == 0.0
    b["head"] = [0.05, 0.0, 1.60]
    assert posture(b, free)["indicators"]["head_side_tilt_deg"]["value"] > 0  # towards the right
    old = posture(b, ("spine03", "neck01"))  # fit 0.2 bones: pelvis and knees are not reported
    assert "pelvis_side_tilt_deg" not in old["indicators"] and "knee_angle_left_deg" in old["not_measured"]
    assert "shoulder_height_difference_cm" in old["indicators"]


def test_fit_recovers_known_posture(truth):
    """A body with pelvis, collarbone, knee, spine and neck posed: the fitted posture indicators (change from rest)
    match the truth. Fit 0.3 without the twist prior twisted a leg on real data; this guards the posed fit."""
    from digitaltrack.bodyscan.fit import POSE_BONES
    from digitaltrack.bodyscan.measure import posture
    model = truth[0]
    p = FitParams(groups=1)
    body = AnnyBody(model, p)
    th = body.init_theta(1, yaw0=math.radians(-90) - body.front_yaw_rest, t0=(0.0, 1.8))
    pose = {"upperarm01.L": [0, 0, 0.35], "upperarm01.R": [0, 0, -0.35], "root": [0.05, 0.06, 0.05],
            "clavicle.L": [0.1, 0.1, 0.0], "lowerleg01.L": [0.08, 0.1, 0.1], "neck01": [0.05, 0.1, 0.1],
            "spine03": [0.05, 0.08, 0.0]}
    with torch.no_grad():
        th["pheno"][:] = torch.tensor([0.4, 0.3, -0.5, 0.8, 0.2, 0.1])
        for b, r in pose.items():
            th["base_rot"][POSE_BONES.index(b)] = torch.tensor(r)
        v, bt, _, _ = body.build(th, with_groups=False)
        _, br, _, _ = body.build({k: (torch.zeros_like(x) if k == "base_rot" else x) for k, x in th.items()},
                                 with_groups=False)
    tb = {n: bt[0, i].numpy() for i, n in enumerate(body.labels)}
    trb = {n: br[0, i].numpy() for i, n in enumerate(body.labels)}
    v = v[0].numpy().astype(np.float64)
    truth_p = posture(tb, POSE_BONES, trb)["indicators"]
    res = fit(_views(v, body.faces.numpy(), seed=1), (0.0, 0.0),
              FitParams(groups=3, iters=300, warmup_iters=40, points_per_frame=500, seed=1), model=model,
              log=lambda m: None)
    got = posture(res["bones"], POSE_BONES, res["bones_rest"])["indicators"]
    for k, t in truth_p.items():
        tol = 0.5 if k.endswith("_cm") else 1.5
        assert abs(got[k]["change_from_rest"] - t["change_from_rest"]) <= tol, (k, got[k], t)
    assert truth_p["pelvis_side_tilt_deg"]["change_from_rest"] < -2  # the pose really moves the pelvis
    # A-pose check: the fitted arm angles and swing match the truth (the truth swings the arms ~16 deg)
    from digitaltrack.bodyscan.measure import pose_check, vertex_parts
    parts = vertex_parts(model)
    t_pc = pose_check(tb, v, parts, {})["measured"]
    names = list(res["bones"])
    groups = [{n: gb[i] for i, n in enumerate(names)} for gb in res["group_bones"]]
    g_pc = pose_check(res["bones"], res["vertices"], parts, {}, group_bones=groups)["measured"]
    arm = ("arm_angle_left_deg", "arm_angle_right_deg", "arm_forward_left_deg", "arm_forward_right_deg")
    diffs = {k: (g_pc[k], t_pc[k]) for k in arm}
    assert all(abs(a - b) <= 3.0 for a, b in diffs.values()), diffs  # 2026-12-09: within 2.0 deg
    assert abs(t_pc["arm_forward_left_deg"]) > 10  # the truth really swings the arms
    assert abs(g_pc["feet_apart_cm"] - t_pc["feet_apart_cm"]) <= 1.5


def test_front_hint_chooses_heading(truth):
    """A face direction opposite to the true front must override the loss (start 2 = facing away)."""
    model, v, faces, _ = truth
    frames = _views(v, faces)
    p = FitParams(groups=1, iters=60, warmup_iters=20, points_per_frame=300)
    true_front = -90.0  # the truth body is built facing the camera at the origin from (0, 1.8): towards -y
    res = fit(frames, (0.0, 0.0), p, model=model, log=lambda m: None, front_hint_deg=true_front + 180)
    r = res["report"]
    assert r["chosen_start"] == 2 and r["heading"]["source"].startswith("face"), r["heading"]


def test_upright_code():
    import cv2

    from digitaltrack.bodyscan.facing import _upright_code
    assert _upright_code([-0.99, 0.0, -0.1]) == cv2.ROTATE_90_CLOCKWISE  # portrait as in the 12-01 export
    assert _upright_code([0.0, -1.0, 0.0]) is None
    assert _upright_code([0.0, 1.0, 0.0]) == cv2.ROTATE_180


def test_heading_tie_rule():
    from digitaltrack.bodyscan.pipeline import _heading_tie
    same = [{"loss": 0.0226, "front_deg_after_warmup": -20}, {"loss": 0.031, "front_deg_after_warmup": 160},
            {"loss": 0.0309, "front_deg_after_warmup": 165}, {"loss": 0.0228, "front_deg_after_warmup": -15}]
    assert not _heading_tie(same, 0.02)  # the two best converge to one front
    flipped = [{"loss": 0.0226, "front_deg_after_warmup": -20}, {"loss": 0.0228, "front_deg_after_warmup": 160}]
    assert _heading_tie(flipped, 0.02)
    assert _heading_tie([{"loss": 0.0300}, {"loss": 0.0303}], 0.02)  # old logs: old rule


def test_extent_flags():
    from digitaltrack.bodyscan.pipeline import add_quality_flags
    m = {"girths": {"waist": {"value_m": 0.9, "support": {"residual_median_mm": 4.0}}}}
    run = {"status": "pass", "stages": {"5_fusion": {"status": "pass", "split_half": {"p95_mm": 10.0}}}}
    sunk = {"stage_6_fit": {"heading_starts": [{"loss": 0.02}],
                            "extent_check_mm": {"fitted_top_minus_scan_top": -25.0, "fitted_lowest_point": -275.0}}}
    add_quality_flags(m, run, sunk)
    assert m["girths"]["waist"]["reliability"] == "not reliable"
    assert any("feet -275.0 mm" in f for f in m["girths"]["waist"]["flags"])


# ---- A-pose check (stage 7) --------------------------------------------------------------------------------------

def _set_arm(bones, s, abd_deg, fwd_deg=0.0):
    """Copy of bones with the upper arm `s` (L/R) pointing abd_deg out and fwd_deg forward from vertical."""
    b = {k: np.asarray(v, float).copy() for k, v in bones.items()}
    f = ((b["eye.L"] + b["eye.R"]) / 2 - b["neck01"])[:2]
    f /= np.linalg.norm(f)
    r = np.array([f[1], -f[0]]) * (1 if s == "R" else -1)
    length = np.linalg.norm(b[f"lowerarm01.{s}"] - b[f"upperarm01.{s}"])
    d = np.array([*(np.tan(np.radians(abd_deg)) * r + np.tan(np.radians(fwd_deg)) * f), -1.0])
    b[f"lowerarm01.{s}"] = b[f"upperarm01.{s}"] + length * d / np.linalg.norm(d)
    return b


def test_pose_check_flags_only_what_it_affects(truth):
    from digitaltrack.bodyscan.measure import girths, pose_check, vertex_parts
    model, v, faces, bones = truth
    parts = vertex_parts(model)
    hz = {k: x.get("height_m") for k, x in girths(v, faces, bones)["girths"].items()}
    ok = pose_check(bones, v, parts, hz)
    assert ok["status"] == "ok" and not ok["effects"], ok["effects"]  # Anny's own A-pose passes
    assert ok["measured"]["arm_clearance_mm"]["waist"]["left"] > 100
    assert "chest" not in ok["measured"]["arm_clearance_mm"]  # the chest slice is under the armpit in any pose

    low = pose_check(_set_arm(_set_arm(bones, "L", 10), "R", 10), v, parts, hz)
    assert low["status"] == "not A-pose"
    assert set(low["effects"]) == {"chest", "waist", "volumes"}
    assert any("further out" in a for a in low["advice"])

    lopsided = pose_check(_set_arm(_set_arm(bones, "L", 48), "R", 25), v, parts, hz)
    assert set(lopsided["effects"]) == {"posture"}
    assert lopsided["measured"]["arm_asymmetry_deg"] == pytest.approx(23, abs=0.5)

    raised = pose_check(_set_arm(_set_arm(bones, "L", 60), "R", 60), v, parts, hz)
    assert set(raised["effects"]) == {"chest"}

    swung = pose_check(_set_arm(_set_arm(bones, "L", 35, 30), "R", 35, 30), v, parts, hz)
    assert set(swung["effects"]) == {"chest", "waist", "hip"}
    assert swung["measured"]["arm_forward_left_deg"] == pytest.approx(30, abs=0.5)

    b = {k: np.asarray(x, float).copy() for k, x in bones.items()}
    mid = (b["foot.L"] + b["foot.R"]) / 2
    b["foot.L"], b["foot.R"] = mid + (b["foot.L"] - mid) * 0.2, mid + (b["foot.R"] - mid) * 0.2
    assert set(pose_check(b, v, parts, hz)["effects"]) == {"volumes"}


def test_pose_effects_mark_measurements_not_reliable():
    from digitaltrack.bodyscan.pipeline import add_quality_flags
    m = {"girths": {g: {"value_m": 0.9, "support": {"residual_median_mm": 3.0}} for g in ("waist", "hip", "chest")},
         "volumes": {"total_l": 70.0}, "posture": {"indicators": {}},
         "pose_check": {"effects": {"chest": ["left arm raised"], "posture": ["arms lopsided"]}}}
    add_quality_flags(m, {"status": "pass", "stages": {"5_fusion": {"split_half": {"p95_mm": 5.0}}}}, None)
    assert m["girths"]["chest"]["reliability"] == "not reliable"
    assert "pose: left arm raised" in m["girths"]["chest"]["flags"]
    assert m["girths"]["waist"]["reliability"] == "ok" and m["girths"]["hip"]["reliability"] == "ok"
    assert m["volumes"]["reliability"] == "ok"
    assert m["posture"]["reliability"] == "not reliable"


# ---- standard A-pose body (display; measurement where it proved steadier) ----------------------------------------

def test_standard_body_keeps_shape_and_hits_pose(truth):
    """The fitted shape in the standard pose: same bone lengths as the shape at zero pose (shape kept), the target
    arm angles and stance reached, upright, centred, on the floor."""
    from digitaltrack.bodyscan.fit import PHENOTYPES
    from digitaltrack.bodyscan.standard_pose import STANDARD, _shape_theta, standard_body
    model = truth[0]
    q = 1 / (1 + np.exp(-np.array([0.4, 0.3, -0.5, 0.8, 0.2, 0.1])))  # the truth's phenotypes after the sigmoid
    ph = dict(zip(PHENOTYPES, q))
    sb = standard_body(ph, 1.02, model=model)
    a = sb["achieved"]
    assert abs(a["arm_angle_left_deg"] - STANDARD["arm_angle_deg"]) < 0.5
    assert abs(a["arm_angle_right_deg"] - STANDARD["arm_angle_deg"]) < 0.5
    assert abs(a["arm_forward_left_deg"]) < 0.5 and abs(a["arm_forward_right_deg"]) < 0.5
    assert abs(a["feet_apart_cm"] - STANDARD["feet_apart_cm"]) < 0.3
    v = sb["vertices"]
    assert abs(v[:, 2].min()) < 1e-9
    body = AnnyBody(model, FitParams(groups=1, device="cpu"))
    with torch.no_grad():
        _, b0, _, _ = body.build(_shape_theta(body, ph, 1.02), with_groups=False)
    b0 = b0[0].numpy()
    bs = np.array([sb["bones"][n] for n in body.labels])
    # bone lengths along each chain are pose-invariant: parent-child distances must match
    for child, parent in (("lowerarm01.L", "upperarm01.L"), ("wrist.R", "lowerarm01.R"), ("lowerleg01.L", "upperleg01.L"),
                          ("foot.R", "lowerleg01.R"), ("head", "neck01")):
        i, j = body.labels.index(child), body.labels.index(parent)
        assert abs(np.linalg.norm(bs[i] - bs[j]) - np.linalg.norm(b0[i] - b0[j])) < 1e-4

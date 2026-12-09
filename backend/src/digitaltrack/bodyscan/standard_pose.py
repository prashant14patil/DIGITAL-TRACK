"""The fitted person in one standard A-pose (2026-12-09).

The stage-6 fit separates body SHAPE (6 Anny phenotypes + scale, fitted to the scan) from POSE (joint rotations, how
the person happened to stand). This module keeps the fitted shape and replaces the pose with one fixed standard
A-pose, the same for every person and every visit:

  arms   STANDARD["arm_angle_deg"] out from vertical in the frontal plane, both sides equal, no forward swing
  legs   ankles STANDARD["feet_apart_cm"] apart, symmetric
  spine, neck, pelvis, knees: the model's neutral (zero) pose, upright, facing -y, feet on the floor (z = 0)

Nothing about the shape is invented: the vertices are Anny evaluated with the fitted phenotypes and scale. The arm
and leg rotations are solved numerically (`_solve_pose`) so the angles hit the targets on each body's proportions.
Used for the avatar display (avatar_apose.*) and, where it proved steadier, for measurements (see measure.py).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

STANDARD_VERSION = "bodyscan-standard-apose-0.1"
STANDARD = {"arm_angle_deg": 30.0, "arm_forward_deg": 0.0, "feet_apart_cm": 25.0}
_ARM, _LEG = ("upperarm01.L", "upperarm01.R"), ("upperleg01.L", "upperleg01.R")


def _shape_theta(body, phenotypes: dict, scale: float):
    """Fit parameters with the fitted shape and zero pose, facing -y at the origin."""
    import torch

    from .fit import PHENOTYPES
    th = body.init_theta(1, yaw0=-math.pi / 2 - body.front_yaw_rest, t0=(0.0, 0.0))
    eps = 1e-6
    with torch.no_grad():
        for i, k in enumerate(PHENOTYPES):
            q = min(max(float(phenotypes[k]), eps), 1 - eps)
            th["pheno"][i] = math.log(q / (1 - q))
        th["scale"].fill_(math.atanh(max(min((float(scale) - 1.0) / body.p.max_scale, 1 - eps), -1 + eps)))
    return {k: v.detach() for k, v in th.items()}


def _angles(b, labels):
    """(arm abduction L, R, arm forward L, R, feet apart m) from bone heads (B, 3) torch tensor."""
    import torch
    ix = {n: labels.index(n) for n in ("eye.L", "eye.R", "neck01", "upperarm01.L", "upperarm01.R", "lowerarm01.L",
                                       "lowerarm01.R", "foot.L", "foot.R")}
    f = ((b[ix["eye.L"]] + b[ix["eye.R"]]) / 2 - b[ix["neck01"]])[:2]
    f = f / f.norm()
    r = torch.stack([f[1], -f[0]])
    out = []
    for s, sign in (("L", -1.0), ("R", 1.0)):
        ua = b[ix[f"lowerarm01.{s}"]] - b[ix[f"upperarm01.{s}"]]
        out.append((torch.atan2(ua[:2] @ (sign * r), -ua[2]), torch.atan2(ua[:2] @ f, -ua[2])))
    feet = (b[ix["foot.L"]] - b[ix["foot.R"]])[:2].norm()
    return out[0][0], out[1][0], out[0][1], out[1][1], feet


def _solve_pose(body, theta, iters: int = 150):
    """Rotations of the upper arms and upper legs that put the body in STANDARD (least squares, Adam)."""
    import torch
    nb = len(body.p.pose_bones)
    idx = [body.p.pose_bones.index(b) for b in _ARM + _LEG]
    rot = torch.zeros(len(idx), 3, requires_grad=True)
    opt = torch.optim.Adam([rot], lr=0.02)
    tgt_a, tgt_f = math.radians(STANDARD["arm_angle_deg"]), math.radians(STANDARD["arm_forward_deg"])
    tgt_feet = STANDARD["feet_apart_cm"] / 100

    def pose_of(r):
        base = torch.zeros(nb, 3)
        return base.index_put((torch.tensor(idx),), r)

    for _ in range(iters):
        th = dict(theta, base_rot=pose_of(rot))
        _, b, _, _ = body.build(th, with_groups=False)
        aL, aR, fL, fR, feet = _angles(b[0], body.labels)
        loss = ((aL - tgt_a) ** 2 + (aR - tgt_a) ** 2 + (fL - tgt_f) ** 2 + (fR - tgt_f) ** 2
                + (10 * (feet - tgt_feet)) ** 2 + 1e-3 * (rot ** 2).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return pose_of(rot.detach())


def standard_body(phenotypes: dict, scale: float, model=None) -> dict:
    """{'vertices' (V,3), 'faces', 'bones' {name: (3,)}, 'achieved' {...}} of the fitted shape in STANDARD."""
    import torch

    from .fit import FitParams, AnnyBody, load_model
    model = model or load_model()
    body = AnnyBody(model, FitParams(groups=1, device="cpu"))
    theta = _shape_theta(body, phenotypes, scale)
    theta["base_rot"] = _solve_pose(body, theta)
    with torch.no_grad():
        v, b, _, _ = body.build(theta, with_groups=False)
        aL, aR, fL, fR, feet = _angles(b[0], body.labels)
    v, b = v[0].numpy().astype(np.float64), b[0].numpy().astype(np.float64)
    fi = [body.labels.index("foot.L"), body.labels.index("foot.R")]
    c = b[fi, :2].mean(0)  # centre between the ankles at x = y = 0, soles on the floor
    shift = np.array([c[0], c[1], v[:, 2].min()])
    v, b = v - shift, b - shift
    return {"vertices": v, "faces": body.faces.numpy(), "bones": {n: b[i] for i, n in enumerate(body.labels)},
            "achieved": {"arm_angle_left_deg": round(math.degrees(float(aL)), 1),
                         "arm_angle_right_deg": round(math.degrees(float(aR)), 1),
                         "arm_forward_left_deg": round(math.degrees(float(fL)), 1),
                         "arm_forward_right_deg": round(math.degrees(float(fR)), 1),
                         "feet_apart_cm": round(float(feet) * 100, 1)}}


def standard_body_of_fit(fit_dir: str | Path, model=None) -> dict:
    """standard_body() with the shape stored in the fit's fit_log.json (phenotypes, scale)."""
    s6 = json.loads((Path(fit_dir) / "fit_log.json").read_text(encoding="utf-8"))["stage_6_fit"]
    return standard_body(s6["phenotypes"], s6["scale"], model=model)


def make_standard_display(fit_dir: str | Path, force: bool = False) -> Path:
    """avatar_apose_colour.ply, avatar_apose_textured.glb (when the scan texture exists) and standard.json: the
    display avatars of display.py / texture.py with the vertices moved to the standard A-pose. Same vertex order,
    colours, texture and body-part labels; only positions change. Display only."""
    import open3d as o3d
    import trimesh

    from .display import make_display
    from .fit import load_model
    fit_dir = Path(fit_dir)
    out = fit_dir / "standard.json"
    if out.is_file() and (fit_dir / "avatar_apose_colour.ply").is_file() and not force:
        tex_ok = not (fit_dir / "avatar_textured.glb").is_file() or (fit_dir / "avatar_apose_textured.glb").is_file()
        if tex_ok:
            return out
    model = load_model()
    sb = standard_body_of_fit(fit_dir, model)
    vs = sb["vertices"]
    make_display(fit_dir)
    col = o3d.io.read_triangle_mesh(str(fit_dir / "avatar_colour.ply"))
    if len(col.vertices) != len(vs):
        raise ValueError("avatar_colour.ply and the standard body differ in vertex count")
    col.vertices = o3d.utility.Vector3dVector(vs)
    col.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(fit_dir / "avatar_apose_colour.ply"), col)
    textured = False
    glb = fit_dir / "avatar_textured.glb"
    if glb.is_file():
        f = np.asarray(sb["faces"], np.int64)
        fuv = model.face_texture_coordinate_indices.cpu().numpy().astype(np.int64)
        pairs = np.unique(np.stack([f.ravel(), fuv.ravel()], 1), axis=0)  # as texture.py splits UV seams
        mesh = trimesh.load(glb, force="mesh", process=False)
        fitted = np.load(fit_dir / "fit_state.npz")["vertices"].astype(np.float64)
        if len(mesh.vertices) != len(pairs) or np.abs(mesh.vertices - fitted[pairs[:, 0]]).max() > 1e-4:
            raise ValueError("avatar_textured.glb vertices do not match the fitted mesh (re-bake the texture)")
        mesh.vertices = vs[pairs[:, 0]]
        mesh.export(fit_dir / "avatar_apose_textured.glb")
        textured = True
    rec = {"version": STANDARD_VERSION, "standard_pose": STANDARD, "achieved": sb["achieved"],
           "front_xy": [0.0, -1.0], "textured": textured,
           "height_m": round(float(vs[:, 2].max() - vs[:, 2].min()), 4),
           "note": "display: the fitted body shape (phenotypes + scale from the scan fit) in one standard A-pose; "
                   "the person's own scan colours; the pose is standardised, not the pose the person stood in"}
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return out

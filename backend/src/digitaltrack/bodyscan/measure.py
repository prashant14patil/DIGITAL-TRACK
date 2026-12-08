"""Stage 7: girths by slicing the fitted Anny mesh with horizontal planes at model-defined landmarks (plan:
"girths by slicing the fitted mesh at fixed landmarks"). Every fitted Anny body shares one topology and rig, so a
landmark defined once on the model lands in the same anatomical place on every person.

Definitions (GIRTH_DEFINITIONS, versioned):
  waist  plane at the mean height of Anny's own waist vertex loop (anny.anthropometry.BASE_MESH_WAIST_VERTICES)
  hip    plane through the most posterior buttock point: the fitted-mesh vertex farthest behind the torso axis
         (front = eyes - neck, horizontal) with height between (hip joints - 0.15 m) and (hip joints + 0.03 m);
         if the slice there is not one loop round both legs (crotch), it moves up in 5 mm steps until it is
  chest  armpit = the highest slice below the shoulder joints in which both arms are separate loops from the
         torso; chest = largest torso girth between (armpit - 0.12 m) and the armpit, arms separate
  (0.1 took hip and chest as band maxima: the hip landed at the crotch and the chest at armpit height, with
  the arms merged into the loop: 1.344 m on the 2026-12-01 recording)
Torso loop = the closed section polygon that contains the torso axis point (mean of the spine / hip joints) at that
height; arm loops are separate polygons and are not counted.

Each girth also reports the scan support at its height (stage-6 residual of scan points within +-2 cm): the girth
is a MODEL value; the support says how closely the scan constrained the model there. Scale is the iPad's own and
not validated until a known-size reference is captured.
"""

from __future__ import annotations

import numpy as np

GIRTH_DEFINITIONS = "bodyscan-girths-0.2"


def _torso_loop(mesh, z: float, axis_xy) -> tuple[float, int] | None:
    """(perimeter of the polygon containing axis_xy, number of polygons) of the horizontal section at z."""
    from shapely.geometry import Point
    sec = mesh.section(plane_origin=[0.0, 0.0, z], plane_normal=[0.0, 0.0, 1.0])
    if sec is None:
        return None
    p2, to3d = sec.to_2D()
    inv = np.linalg.inv(to3d)
    q = inv @ np.array([axis_xy[0], axis_xy[1], z, 1.0])
    polys = p2.polygons_closed
    for pg in polys:
        if pg is not None and pg.contains(Point(q[0], q[1])):
            return float(pg.exterior.length), len(polys)
    return None


def girths(vertices: np.ndarray, faces: np.ndarray, bones: dict, residual_points: np.ndarray | None = None) -> dict:
    import trimesh
    from anny.anthropometry import BASE_MESH_WAIST_VERTICES

    mesh = trimesh.Trimesh(vertices, faces, process=False)
    spine = np.array([bones[b] for b in ("spine01", "spine02", "spine03", "spine04", "spine05")])
    hips = np.array([bones["upperleg01.L"], bones["upperleg01.R"]])
    axis_xy = np.concatenate([spine, hips])[:, :2].mean(0)
    hip_mid_xy = hips[:, :2].mean(0)
    z_waist = float(vertices[BASE_MESH_WAIST_VERTICES, 2].mean())
    z_hipjoint = float(hips[:, 2].mean())
    z_shoulder = float(np.mean([bones["shoulder01.L"][2], bones["shoulder01.R"][2]]))

    out: dict = {"definitions": GIRTH_DEFINITIONS, "source": "slice of the fitted Anny mesh (stage 6)",
                 "scale_validated": False, "units": "m", "girths": {}}

    def support(z):
        if residual_points is None:
            return None
        sel = np.abs(residual_points[:, 0] - z) <= 0.02
        r = residual_points[sel, 1]
        return {"scan_points": int(sel.sum()), "residual_median_mm": round(float(np.median(r)) * 1000, 1)
                if len(r) else None, "residual_p95_mm": round(float(np.percentile(r, 95)) * 1000, 1) if len(r) else None}

    w = _torso_loop(mesh, z_waist, axis_xy)
    out["girths"]["waist"] = ({"value_m": round(w[0], 4), "height_m": round(z_waist, 4), "polygons_in_slice": w[1],
                               "support": support(z_waist)} if w else {"value_m": None, "reason": "no torso loop"})
    eyes = (np.asarray(bones["eye.L"]) + np.asarray(bones["eye.R"])) / 2
    front = (eyes - np.asarray(bones["neck01"]))[:2]
    front /= np.linalg.norm(front)
    band = np.nonzero((vertices[:, 2] > z_hipjoint - 0.15) & (vertices[:, 2] < z_hipjoint + 0.03))[0]
    near = band[np.linalg.norm(vertices[band, :2] - axis_xy, axis=1) < 0.25]  # torso, not hands
    behind = (vertices[near, :2] - axis_xy) @ front
    v_butt = int(near[np.argmin(behind)])
    z_hip, h = float(vertices[v_butt, 2]), None
    while z_hip < z_waist - 0.02:
        r = _torso_loop(mesh, z_hip, hip_mid_xy)
        if r is not None:
            h = (r[0], z_hip, r[1])
            break
        z_hip += 0.005
    out["girths"]["hip"] = ({"value_m": round(h[0], 4), "height_m": round(h[1], 4), "polygons_in_slice": h[2],
                             "landmark_vertex": v_butt, "support": support(h[1])} if h else
                            {"value_m": None, "reason": "no loop round both legs below the waist"})

    z_arm = None
    for z in np.arange(z_shoulder - 0.02, z_shoulder - 0.40, -0.005):
        r = _torso_loop(mesh, float(z), axis_xy)
        if r is not None and r[1] >= 3:
            z_arm = float(z)
            break
    c = None
    if z_arm is not None:
        for z in np.arange(z_arm - 0.12, z_arm + 1e-9, 0.005):
            r = _torso_loop(mesh, float(z), axis_xy)
            if r is not None and r[1] >= 3 and (c is None or r[0] > c[0]):
                c = (r[0], float(z), r[1])
    out["girths"]["chest"] = ({"value_m": round(c[0], 4), "height_m": round(c[1], 4), "polygons_in_slice": c[2],
                               "armpit_z_m": round(z_arm, 4), "support": support(c[1])} if c else
                              {"value_m": None, "reason": "arms never separate from the torso below the shoulders"})
    out["landmarks_m"] = {"waist_z": round(z_waist, 4), "hip_joint_z": round(z_hipjoint, 4),
                          "shoulder_joint_z": round(z_shoulder, 4), "top_z": round(float(vertices[:, 2].max()), 4)}
    out["height_of_fitted_body_m"] = round(float(vertices[:, 2].max() - vertices[:, 2].min()), 4)
    return out


# ---- stage 7: segment volumes -------------------------------------------------------------------------------------

VOLUME_DEFINITIONS = "bodyscan-volumes-0.1"
PARTS = ("head", "trunk", "left_arm", "right_arm", "left_leg", "right_leg")


def _bone_part(b: str) -> str:
    if b.endswith((".L", ".R")):
        side = "left" if b.endswith(".L") else "right"
        if b.startswith(("upperleg", "lowerleg", "foot", "toe")):
            return side + "_leg"
        if b.startswith(("upperarm", "lowerarm", "wrist", "finger", "metacarpal")):
            return side + "_arm"
        if b.startswith("eye"):
            return "head"
        return "trunk"  # pelvis, clavicle, shoulder
    return "head" if b in ("neck01", "neck02", "neck03", "head") else "trunk"


def vertex_parts(model) -> np.ndarray:
    """(V,) part index into PARTS per Anny vertex: the part whose bones carry the largest summed skinning weight."""
    labels = list(model.bone_labels)
    bone_part = np.array([PARTS.index(_bone_part(b)) for b in labels])
    bi = model.vertex_bone_indices.cpu().numpy()
    bw = model.vertex_bone_weights.cpu().numpy()
    acc = np.zeros((bi.shape[0], len(PARTS)))
    rows = np.arange(bi.shape[0])
    for k in range(bi.shape[1]):
        np.add.at(acc, (rows, bone_part[bi[:, k]]), bw[:, k])
    return acc.argmax(1)


def _capped_volume(v: np.ndarray, sub: np.ndarray) -> tuple[float, int]:
    """Signed volume of a mesh piece whose open boundary loops are closed by fans to each loop's centroid.
    Neighbouring pieces get the same caps with opposite orientation, so piece volumes sum to the whole."""
    a, b, c = v[sub[:, 0]], v[sub[:, 1]], v[sub[:, 2]]
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
    e = np.concatenate([sub[:, [0, 1]], sub[:, [1, 2]], sub[:, [2, 0]]])
    have = set(map(tuple, e.tolist()))
    nxt = {}
    for x, y in e.tolist():
        if (y, x) not in have:
            nxt[x] = y
    loops, seen = 0, set()
    for s0 in list(nxt):
        if s0 in seen:
            continue
        loop, cur = [], s0
        while cur not in seen and cur in nxt:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if len(loop) < 3:
            continue
        loops += 1
        cen = v[loop].mean(0)
        p, q = v[loop], v[np.roll(loop, -1)]
        vol += float(np.einsum("ij,ij->i", q, np.cross(p, cen[None].repeat(len(loop), 0))).sum() / 6)
    return vol, loops


def segment_volumes(vertices: np.ndarray, faces: np.ndarray, part_of_vertex: np.ndarray) -> dict:
    """Volumes (litres) of head, trunk, arms and legs of the fitted body: main skin shell only (eyes and mouth
    shells dropped), faces split by skinning-weight part, each piece closed at its cuts."""
    import trimesh
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    comp = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(faces))
    main = np.bincount(comp).argmax()
    f = faces[comp == main]
    vp = part_of_vertex[f]
    fp = np.where(vp[:, 1] == vp[:, 2], vp[:, 1], vp[:, 0])  # majority of the three (first vertex if all differ)
    out = {}
    total = 0.0
    for i, name in enumerate(PARTS):
        vol, loops = _capped_volume(vertices, f[fp == i])
        total += vol
        out[name] = {"value_l": round(vol * 1000, 2), "cut_loops": loops}
    whole = float(trimesh.Trimesh(vertices, f, process=False).volume)
    return {"definitions": VOLUME_DEFINITIONS, "source": "fitted Anny mesh (stage 6), main skin shell",
            "units": "L", "parts": out, "total_l": round(whole * 1000, 2),
            "sum_check_ml": round((total - whole) * 1e6, 3),
            "notes": ["parts are cut where Anny's skinning weights change bone group, not at anatomical planes",
                      "volume scales with the cube of the scan scale: a 1 % scale error is about 3 % in volume",
                      "geometry only: a volume says nothing about fat, muscle or density"]}


# ---- stage 7: posture --------------------------------------------------------------------------------------------

POSTURE_DEFINITIONS = "bodyscan-posture-0.2"  # 0.2: pelvis and knees (fit 0.3), change from the rest skeleton

# indicator -> bones that must be free in the fit for it to say anything about the person
_NEEDS = {"shoulder_height_difference_cm": ("spine03", "clavicle.L", "clavicle.R"),
          "trunk_side_lean_deg": ("spine03",), "trunk_forward_lean_deg": ("spine03",),
          "head_forward_cm": ("neck01",), "head_forward_angle_deg": ("neck01",), "head_side_tilt_deg": ("neck01",),
          "pelvis_side_tilt_deg": ("root",), "pelvis_forward_tilt_deg": ("root",),
          "knee_angle_left_deg": ("lowerleg01.L",), "knee_angle_right_deg": ("lowerleg01.R",)}
_NOT_MEASURABLE = {"whole-body lean": "the fitted body stands upright by construction; sway is absorbed",
                   "spine curvature / scoliosis screening": "too few spine joints are fitted"}


def _indicators(bones: dict) -> dict[str, float]:
    B = {k: np.asarray(v, float) for k, v in bones.items()}
    eyes = (B["eye.L"] + B["eye.R"]) / 2
    fwd = (eyes - B["neck01"])[:2]
    fwd = fwd / np.linalg.norm(fwd)
    right = np.array([fwd[1], -fwd[0]])  # z up, facing fwd: the person's right
    sh_mid = (B["shoulder01.L"] + B["shoulder01.R"]) / 2
    hip_mid = (B["upperleg01.L"] + B["upperleg01.R"]) / 2

    def ang(vec, axis):  # degrees from vertical, positive towards axis
        return float(np.degrees(np.arctan2(vec[:2] @ axis, vec[2])))

    def knee(side, outward):  # frontal-plane bend at the knee; positive = knee outward (bow-leg direction)
        h, k, a = B[f"upperleg01.{side}"], B[f"lowerleg01.{side}"], B[f"foot.{side}"]
        t, sh = k - h, a - k
        lat = lambda v: np.array([v[:2] @ outward, v[2]])  # noqa: E731
        t2, s2 = lat(t), lat(sh)
        return float(np.degrees(np.arctan2(t2[1] * s2[0] - t2[0] * s2[1], t2 @ s2)))

    trunk, neck = sh_mid - hip_mid, B["head"] - sh_mid
    hl, hr = B["upperleg01.L"], B["upperleg01.R"]
    pel = B["spine04"] - B["root"]  # moves only with the pelvis (root) rotation
    return {"shoulder_height_difference_cm": float(B["shoulder01.L"][2] - B["shoulder01.R"][2]) * 100,
            "trunk_side_lean_deg": ang(trunk, right), "trunk_forward_lean_deg": ang(trunk, fwd),
            "head_forward_cm": float((B["head"] - sh_mid)[:2] @ fwd) * 100,
            "head_forward_angle_deg": ang(neck, fwd), "head_side_tilt_deg": ang(neck, right),
            "pelvis_side_tilt_deg": float(np.degrees(np.arctan2(hl[2] - hr[2], np.linalg.norm((hl - hr)[:2])))),
            "pelvis_forward_tilt_deg": ang(pel, fwd),
            "knee_angle_left_deg": knee("L", -right), "knee_angle_right_deg": knee("R", right)}


_SIGN = {"shoulder_height_difference_cm": "positive = left shoulder higher",
         "trunk_side_lean_deg": "positive = upper body leans to the right",
         "trunk_forward_lean_deg": "positive = upper body leans forward",
         "head_forward_cm": "positive = head joint in front of the shoulder line",
         "head_forward_angle_deg": "positive = forward", "head_side_tilt_deg": "positive = towards the right",
         "pelvis_side_tilt_deg": "positive = left hip joint higher",
         "pelvis_forward_tilt_deg": "positive = pelvis tipped forward (change from rest is the meaningful part)",
         "knee_angle_left_deg": "positive = knee outward (bow-leg direction), negative = inward",
         "knee_angle_right_deg": "positive = knee outward (bow-leg direction), negative = inward"}


def posture(bones: dict, free_bones: tuple[str, ...], rest: dict | None = None) -> dict:
    """Posture indicators from the fitted joints (floor frame, z up). An indicator is reported only if the fit could
    move the joints it depends on; otherwise it would describe the body model, not the person. With the rest
    skeleton (same shape, zero pose) each value also carries `rest` and `change_from_rest`: the model's own built-in
    posture is in every absolute value. Wellness screening only, never a diagnosis."""
    free = set(free_bones)
    val = _indicators(bones)
    rv = _indicators(rest) if rest is not None else None
    ind, not_measured = {}, dict(_NOT_MEASURABLE)
    for k, v in val.items():
        miss = [b for b in _NEEDS[k] if b not in free]
        if k.startswith(("shoulder",)) and "spine03" in free and miss:
            pass  # spine03 alone moves the shoulders; collarbones not free: still reported, said in `from`
        elif miss:
            not_measured[k] = f"not free in the fit: {', '.join(miss)}"
            continue
        e = {"value": round(v, 1), "sign": _SIGN[k],
             "from": "fitted joints" + (f" (not free: {', '.join(miss)})" if miss else "")}
        if rv is not None:
            e["rest"] = round(rv[k], 1)
            e["change_from_rest"] = round(v - rv[k], 1)
        ind[k] = e
    return {"definitions": POSTURE_DEFINITIONS, "free_joints_in_fit": list(free_bones), "indicators": ind,
            "not_measured": not_measured,
            "notes": ["compare visits of the same person (change_from_rest where given) rather than reading one "
                      "value against a norm",
                      "wellness screening only, not a diagnosis"]}

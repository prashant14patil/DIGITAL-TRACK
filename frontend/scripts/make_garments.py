"""Generate the avatar viewer's garment regions (display only) from garment_rules.json.

Run with the backend venv, from the repo root:
    backend\\.venv\\Scripts\\python frontend\\scripts\\make_garments.py

Reads  frontend/src/garments/garment_rules.json  (the editable cut lines)
Writes frontend/src/garments/anny_garments.json  (per garment: face-index ranges + a signed edge field per face corner)

The rules are evaluated once on the Anny template (default topology, Apache-2.0 code / CC0 assets) as a signed
field per vertex (> 0 inside the garment); the viewer clips the shell triangles where the field crosses zero, so the
cut lines are smooth instead of following the mesh's triangle edges. Anny's face numbering is the same for every scan, shape and pose, and the viewer's meshes (avatar*.glb,
avatar*_colour.ply) keep Anny's face order, so one face list fits every avatar. This script only READS the Anny model
and the skinning-weight body parts; nothing in the measurement pipeline reads its output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))
GARMENT_DIR = ROOT / "frontend" / "src" / "garments"


def ranges(idx: np.ndarray) -> list[list[int]]:
    """Sorted face indices -> inclusive [start, end] runs (compact, still readable)."""
    idx = np.unique(idx)
    if not len(idx):
        return []
    br = np.flatnonzero(np.diff(idx) != 1)
    starts = np.r_[idx[0], idx[br + 1]]
    ends = np.r_[idx[br], idx[-1]]
    return [[int(s), int(e)] for s, e in zip(starts, ends)]


def along(c: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Metres along the joint a -> joint b line of each point's projection (0 at a, |b - a| at b)."""
    d = b - a
    return (c - a) @ d / np.linalg.norm(d)


def garment_fields(v, part_w, parts, joints, rules) -> dict[str, np.ndarray]:
    """Signed field per template vertex for each garment, metres-like, > 0 inside the garment.

    Combined like signed distances: min() = both conditions, max() = either. Body-part borders use the skinning
    weights (continuous, zero on the part border), scaled by PART_SCALE_M so they mix with the metric cut lines.
    The viewer clips the shell triangles at field = 0 (the garment edge) and field = band (the edge trim)."""
    cut = rules["cuts"]
    S = rules["part_scale_m"]
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    W = lambda *names: part_w[:, [parts.index(n) for n in names]].sum(1)
    union = lambda *names: (2 * W(*names) - 1) * S  # > 0 where these parts carry most of the skinning weight
    lm = rules["landmarks"]
    J = lambda name, side: joints[f"{lm[name]}.{side}"]
    neck = joints[lm["neck"]]
    hip_z = (J("hip", "L")[2] + J("hip", "R")[2]) / 2
    waist_z = hip_z + cut["waist_line"]["frac_hip_to_neck"] * (neck[2] - hip_z)

    # crew neckline: open above neck01 minus a drop that runs from the front to the back of the neck
    ring = (W("trunk") > 0.5) & (z > neck[2] - 0.05)
    yf, yb = y[ring].min(), y[ring].max()
    t = np.clip((y - yf) / max(yb - yf, 1e-9), 0, 1)
    neck_f = (neck[2] - ((1 - t) * cut["crew_neck"]["drop_front_m"] + t * cut["crew_neck"]["drop_back_m"])) - z

    def limb_cut(limb, a, b, frac):  # inside the limb's cut, or not on that limb at all
        out = []
        for side, s in (("left", "L"), ("right", "R")):
            A, B = J(a, s), J(b, s)
            keep = frac * np.linalg.norm(B - A) - along(v, A, B)
            out.append(np.maximum(keep, -union(f"{side}_{limb}")))
        return np.minimum(*out)

    sleeves = limb_cut("arm", "shoulder", "elbow", cut["sleeve_end"]["frac_shoulder_to_elbow"])
    thighs = limb_cut("leg", "hip", "knee", cut["leg_end"]["frac_hip_to_knee"])
    tee = np.minimum.reduce([union("trunk", "left_arm", "right_arm"), z - waist_z, neck_f, sleeves])
    shorts = np.minimum.reduce([union("trunk", "left_leg", "right_leg"), waist_z - z, thighs])

    sh_x = (abs(J("shoulder", "L")[0]) + abs(J("shoulder", "R")[0])) / 2
    sh_z = (J("shoulder", "L")[2] + J("shoulder", "R")[2]) / 2
    ah = cut["tank_armhole"]
    no_armhole = np.maximum(ah["strap_outer_frac_of_shoulder_x"] * sh_x - np.abs(x), (sh_z - ah["armpit_drop_m"]) - z)
    sc = cut["tank_scoop_front"]
    r = np.sqrt((x / sc["half_width_m"]) ** 2 + ((z - neck[2]) / sc["depth_m"]) ** 2)
    no_scoop = np.maximum((r - 1) * min(sc["half_width_m"], sc["depth_m"]), y - neck[1])
    rb = cut["tank_racerback"]
    z_lo, x_top = sh_z - rb["bottom_drop_m"], rb["x_top_frac_of_shoulder_x"] * sh_x
    x_rb = rb["x_bottom_m"] + (x_top - rb["x_bottom_m"]) * np.clip((z - z_lo) / (neck[2] - z_lo), 0, 1)
    no_racer = np.maximum.reduce([neck[1] - y, z_lo - z, x_rb - np.abs(x)])
    tank = np.minimum.reduce([union("trunk"), z - waist_z, neck_f, no_armhole, no_scoop, no_racer])
    return {"tee": tee, "tank": tank, "shorts": shorts}


def encode(field: np.ndarray, f: np.ndarray, unit_m: float, clamp: int) -> dict:
    """Faces where any corner is inside (field > 0) as ranges, plus their corner values in `unit_m` steps."""
    q = np.clip(np.round(field[f] / unit_m), -clamp, clamp).astype(int)  # (F, 3), after rounding
    faces = np.flatnonzero((q > 0).any(1))
    q = q[faces]
    return {"faces": ranges(faces), "corners": q.ravel().tolist(), "face_total": int(len(faces))}


def main() -> None:
    from digitaltrack.bodyscan.fit import load_model
    from digitaltrack.bodyscan.measure import PARTS, _bone_part

    rules = json.loads((GARMENT_DIR / "garment_rules.json").read_text(encoding="utf-8"))
    model = load_model()
    v = model.template_vertices.cpu().numpy().astype(np.float64)
    f = model.faces.cpu().numpy().astype(np.int64)
    heads = model.template_bone_heads.cpu().numpy().astype(np.float64)
    labels = list(model.bone_labels)
    joints = {n: heads[i] for i, n in enumerate(labels)}
    # summed skinning weight per body part (the same parts as measure.vertex_parts, which takes the argmax)
    bone_part = np.array([PARTS.index(_bone_part(b)) for b in labels])
    bi = model.vertex_bone_indices.cpu().numpy()
    bw = model.vertex_bone_weights.cpu().numpy()
    part_w = np.zeros((len(v), len(PARTS)))
    for k in range(bi.shape[1]):
        np.add.at(part_w, (np.arange(len(v)), bone_part[bi[:, k]]), bw[:, k])
    part_w /= np.maximum(part_w.sum(1, keepdims=True), 1e-12)

    fields = garment_fields(v, part_w, list(PARTS), joints, rules)
    unit, clamp = rules["field_unit_m"], rules["field_clamp"]
    out = {
        "version": "anny-garments-0.2",
        "rules_version": rules["version"],
        "generated_by": "frontend/scripts/make_garments.py from garment_rules.json on the Anny template",
        "topology": "anny default (Apache-2.0 code, CC0 assets)",
        "face_count": int(len(f)),
        "field_unit_m": unit,
        "band_m": rules["band_m"],
        "outfits": rules["outfits"],
        "garments": {k: encode(fld, f, unit, clamp) for k, fld in fields.items()},
        "note": "display only; never read by the measurement pipeline",
    }
    path = GARMENT_DIR / "anny_garments.json"
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(path, {k: g["face_total"] for k, g in out["garments"].items()}, f"{path.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()

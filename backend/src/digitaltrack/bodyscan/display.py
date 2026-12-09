"""Display data for the web avatar viewer (display only: no number in a report comes from here).

- avatar_colour.ply: the fitted Anny mesh (fit_state.npz) with per-vertex colours taken from the scan itself: the
  coloured fused cloud of the same run (stage 5, RGB from the keyframes). So the avatar wears what the person wore,
  as colour on the fitted body shape. Loose clothing geometry is NOT modelled: the shape is the fitted body.
- display.json: body part per vertex (same skinning-weight parts as the segment volumes, measure.PARTS), colour
  coverage and the parameters used.

Colour of a vertex = median colour of the fused points within RADIUS_M whose normal faces the same way (dot >
NORMAL_DOT), so an arm does not take the torso's colour. Vertices without such points get the colour of the nearest
coloured vertex along the mesh (a few rings of neighbour propagation), else stay uncoloured (grey).
Both files are made once per fit folder and then served as they are.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DISPLAY_VERSION = "bodyscan-display-0.1"
RADIUS_M = 0.03
K_NEIGHBOURS = 24
NORMAL_DOT = 0.2
PROPAGATE_RINGS = 12
GREY = np.array([0.72, 0.75, 0.80])


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def transfer_colours(v: np.ndarray, f: np.ndarray, pts: np.ndarray, cols: np.ndarray,
                     pnormals: np.ndarray | None) -> tuple[np.ndarray, dict]:
    """(V,3) colours in 0..1 and coverage stats. Pure function (tested on synthetic data)."""
    from scipy.spatial import cKDTree

    vn = _vertex_normals(v, f)
    d, idx = cKDTree(pts).query(v, k=min(K_NEIGHBOURS, len(pts)), distance_upper_bound=RADIUS_M)
    out = np.zeros_like(v)
    have = np.zeros(len(v), bool)
    for i in range(len(v)):
        ok = np.isfinite(d[i])
        j = idx[i][ok]
        if pnormals is not None and len(j):
            j = j[np.abs(pnormals[j] @ vn[i]) > NORMAL_DOT]  # cloud normals face the camera: sign is not reliable
        if len(j):
            out[i] = np.median(cols[j], axis=0)
            have[i] = True
    direct = int(have.sum())
    # fill holes from coloured neighbours, ring by ring
    nbr = [[] for _ in range(len(v))]
    for a, b, c in f:
        nbr[a] += (b, c); nbr[b] += (a, c); nbr[c] += (a, b)
    for _ in range(PROPAGATE_RINGS):
        new = []
        for i in np.flatnonzero(~have):
            src = [j for j in nbr[i] if have[j]]
            if src:
                new.append((i, out[src].mean(axis=0)))
        if not new:
            break
        for i, c in new:
            out[i], have[i] = c, True
    out[~have] = GREY
    return out, {"from_scan": round(direct / len(v), 3), "filled_from_neighbours": round((have.sum() - direct) / len(v), 3),
                 "uncoloured": round(float((~have).mean()), 3)}


def make_display(fit_dir: str | Path, force: bool = False) -> Path:
    """Write avatar_colour.ply and display.json into the fit folder (once); returns display.json."""
    import open3d as o3d

    from .fit import load_model
    from .measure import PARTS, vertex_parts

    fit_dir = Path(fit_dir)
    out = fit_dir / "display.json"
    if out.is_file() and (fit_dir / "avatar_colour.ply").is_file() and not force:
        return out
    st = np.load(fit_dir / "fit_state.npz")
    v, f = st["vertices"].astype(np.float64), st["faces"].astype(np.int64)
    fused = fit_dir.parent / "fused.ply"
    pc = o3d.io.read_point_cloud(str(fused)) if fused.is_file() else None
    if pc is not None and pc.has_colors() and len(pc.points):
        cols, cov = transfer_colours(v, f, np.asarray(pc.points), np.asarray(pc.colors),
                                     np.asarray(pc.normals) if pc.has_normals() else None)
        src = f"{fused.parent.name}/fused.ply"
    else:
        cols, cov, src = np.tile(GREY, (len(v), 1)), {"from_scan": 0.0}, None
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    mesh.vertex_colors = o3d.utility.Vector3dVector(cols)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(fit_dir / "avatar_colour.ply"), mesh)
    parts = vertex_parts(load_model())
    # facing direction for the viewer's Front/Side/Back: person's left = left-arm minus right-arm centroid,
    # front = left x up (z up)
    left = v[parts == PARTS.index("left_arm")].mean(0) - v[parts == PARTS.index("right_arm")].mean(0)
    front = np.cross([left[0], left[1], 0.0], [0.0, 0.0, 1.0])
    front /= max(np.linalg.norm(front), 1e-9)
    rec = {"version": DISPLAY_VERSION, "parts": list(PARTS), "vertex_part": parts.astype(int).tolist(),
           "front_xy": [round(float(front[0]), 4), round(float(front[1]), 4)],
           "colour_source": src, "colour_coverage": cov,
           "params": {"radius_m": RADIUS_M, "k": K_NEIGHBOURS, "normal_dot": NORMAL_DOT, "rings": PROPAGATE_RINGS},
           "note": "display only: scan colours on the fitted body shape; loose clothing geometry is not modelled"}
    out.write_text(json.dumps(rec), encoding="utf-8")
    return out

"""Texture of the fitted avatar from the full-resolution RGB keyframes (display only; nothing is measured here).

display.py colours the 13.7k avatar vertices from the fused cloud (LiDAR resolution, ~2 cm detail). This bakes a
UV texture image instead: Anny's own texture coordinates (default topology, CC0 assets) are rasterised into an
atlas, every texel becomes a 3D point on the fitted mesh, and that point is looked up in the 1920x1440 RGB
keyframes it is visible in.

Per keyframe k: kf0-floor -> camera = inv(floor_from_cam) @ inv(pose_k) (fixed iPad: one floor_from_cam; the person
turns, which the stage-5 poses describe). A texel takes a keyframe's colour only if
  - its surface faces the camera (cos > MIN_COS),
  - the ray from the camera reaches it first (Open3D raycast on the avatar, tolerance VIS_TOL_M), and
  - the LiDAR depth at that pixel agrees with the avatar depth within DEPTH_TOL_M (else the pixel shows the wall,
    an arm in front, or the body is off by sway there).
Colours are averaged with weight cos^POWER, so the most frontal views dominate (sharper than a plain mean when sway
misaligns the views). Texels seen by no keyframe (or only at a slant) blend into the per-vertex scan colours of display.py; the atlas
is then dilated over the UV seams.
Limits: one fitted pose for all keyframes (the per-group sway poses are not saved), so detail blurs where the person
moved; loose clothing is colour on the fitted body, not geometry.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TEXTURE_VERSION = "bodyscan-texture-0.1"
SIZE = 2048
MIN_COS = 0.45
POWER = 6
VIS_TOL_M = 0.01
DEPTH_TOL_M = 0.04
EDGE_PX = 1  # depth pixels around the sample that must agree too (3x3)
FULL_WEIGHT = 0.2  # summed cos^POWER at which a texel uses only keyframe colour (one view at cos 0.77)


def _barycentric(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - w1 - w2, w1, w2], -1)


def _sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear colours at pixel positions (x, y); maps laid out 1024 wide (cv2.remap needs sides < 32767)."""
    import cv2
    n, w = len(x), 1024
    pad = (-n) % w
    mx = np.concatenate([x, np.zeros(pad)]).astype(np.float32).reshape(-1, w)
    my = np.concatenate([y, np.zeros(pad)]).astype(np.float32).reshape(-1, w)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR).reshape(-1, 3)[:n].astype(np.float64)


def rasterise_atlas(uv: np.ndarray, fuv: np.ndarray, size: int):
    """Texel -> (triangle, barycentrics). Returns rows, cols, tri, bary for every covered texel."""
    import cv2
    ids = np.zeros((size, size), np.float32)  # triangle id + 1 (exact in float32 below 2^24)
    px = np.stack([uv[:, 0] * size - 0.5, (1 - uv[:, 1]) * size - 0.5], 1)
    for t, tri in enumerate(fuv):
        cv2.fillConvexPoly(ids, np.round(px[tri] * 16).astype(np.int32), float(t + 1), lineType=cv2.LINE_8, shift=4)
    rows, cols = np.nonzero(ids)
    tri = ids[rows, cols].astype(np.int64) - 1
    p = np.stack([cols, rows], 1).astype(np.float64)
    bary = _barycentric(p, px[fuv[tri, 0]], px[fuv[tri, 1]], px[fuv[tri, 2]])
    return rows, cols, tri, np.clip(bary, 0, 1) / np.clip(bary, 0, 1).sum(1, keepdims=True)


def bake_texture(fit_dir: str | Path, size: int = SIZE, force: bool = False, progress=print) -> Path:
    """Write texture.jpg, avatar_textured.glb and texture.json into the fit folder; returns texture.json."""
    import cv2
    import open3d as o3d
    import trimesh

    from ..rgbd.stray import iter_rgb_frames, load_stray
    from .display import _vertex_normals
    from .fit import load_model
    from .measure import vertex_parts
    from .segment import _floor_frame

    fit_dir = Path(fit_dir)
    out = fit_dir / "texture.json"
    if out.is_file() and (fit_dir / "avatar_textured.glb").is_file() and not force:
        return out
    log5 = json.loads((fit_dir.parent / "run_log.json").read_text(encoding="utf-8"))
    root = Path(log5["input"]["recording"])
    if not (root / "rgb.mp4").is_file():
        raise FileNotFoundError(f"recording not available for the texture: {root}")
    st = np.load(fit_dir / "fit_state.npz")
    v, f = st["vertices"].astype(np.float64), st["faces"].astype(np.int64)
    model = load_model()
    if not np.array_equal(model.faces.cpu().numpy(), f):
        raise ValueError("avatar faces differ from Anny's: cannot use Anny's texture coordinates")
    uv = model.texture_coordinates.cpu().numpy().astype(np.float64)
    fuv = model.face_texture_coordinate_indices.cpu().numpy().astype(np.int64)
    vn = _vertex_normals(v, f)

    rows, cols, tri, bary = rasterise_atlas(uv, fuv, size)
    P = np.einsum("nk,nkd->nd", bary, v[f[tri]])
    N = np.einsum("nk,nkd->nd", bary, vn[f[tri]])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    progress(f"texture: {len(P)} texels to colour ({size}x{size} atlas)")

    fl = log5["stages"]["3_segmentation"]["floor"]
    floor_from_cam = _floor_frame(np.asarray(fl["normal_cam"], float), float(fl["camera_height_m"]))
    cam_from_floor = np.linalg.inv(floor_from_cam)
    poses = [np.array(t) for t in log5["stages"]["5_fusion"]["poses"]]
    vidx = log5["stages"]["4_clouds"]["view_index"]
    rec = load_stray(root, target_fps=log5["params"]["target_fps"])
    by_index = {x.index: x for x in rec.views}
    frames = {by_index[x].source["frame"]: k for k, x in enumerate(vidx)}

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    acc = np.zeros((len(P), 3))
    wsum = np.zeros(len(P))
    used = []
    for n, img in iter_rgb_frames(root, sorted(frames), None):
        k = frames[n]
        view = by_index[vidx[k]]
        T = cam_from_floor @ np.linalg.inv(poses[k])
        C = np.linalg.inv(T)[:3, 3]
        Pc = P @ T[:3, :3].T + T[:3, 3]
        z = Pc[:, 2]
        d = C - P
        dist = np.linalg.norm(d, axis=1)
        cos = (N * d).sum(1) / np.maximum(dist, 1e-9)
        K = view.intrinsics
        ud = K.fx * Pc[:, 0] / np.maximum(z, 1e-6) + K.cx
        vd = K.fy * Pc[:, 1] / np.maximum(z, 1e-6) + K.cy
        ok = (cos > MIN_COS) & (z > 0.1) & (ud >= 0) & (ud <= K.width - 1) & (vd >= 0) & (vd <= K.height - 1)
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        dirs = (P[idx] - C) / dist[idx, None]
        rays = np.concatenate([np.tile(C, (len(idx), 1)), dirs], 1).astype(np.float32)
        t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        idx = idx[np.abs(t_hit - dist[idx]) < VIS_TOL_M]
        # LiDAR depth must agree at the pixel AND its neighbours: near the body outline a neighbour sees the wall,
        # so texels there are left to views that see them face-on (stops background colour bleeding in)
        r0, c0 = np.round(vd[idx]).astype(int), np.round(ud[idx]).astype(int)
        good = np.ones(len(idx), bool)
        for dr in range(-EDGE_PX, EDGE_PX + 1):
            for dc in range(-EDGE_PX, EDGE_PX + 1):
                dd = view.depth_m[np.clip(r0 + dr, 0, K.height - 1), np.clip(c0 + dc, 0, K.width - 1)]
                good &= np.isfinite(dd) & (np.abs(dd - z[idx]) < DEPTH_TOL_M)
        idx = idx[good]
        if not len(idx):
            continue
        sx, sy = img.shape[1] / K.width, img.shape[0] / K.height
        col = _sample(img, (ud[idx] + 0.5) * sx - 0.5, (vd[idx] + 0.5) * sy - 0.5)
        w = cos[idx] ** POWER
        acc[idx] += w[:, None] * col
        wsum[idx] += w
        used.append({"keyframe": k, "texels": int(len(idx))})
    seen = wsum > 0
    progress(f"texture: {seen.mean():.1%} of texels seen in {len(used)} keyframes")

    # texels seen by no keyframe (or only weakly, at a slant) fall back to the per-vertex scan colours of
    # display.py (fused cloud, coherent but coarse), blended by how well the texel was seen
    from .display import make_display
    make_display(fit_dir)
    vc = np.asarray(o3d.io.read_triangle_mesh(str(fit_dir / "avatar_colour.ply")).vertex_colors)[:, ::-1] * 255
    fallback = np.einsum("nk,nkd->nd", bary, vc[f[tri]])
    alpha = np.clip(wsum / FULL_WEIGHT, 0, 1)[:, None]
    sharp = np.where(seen[:, None], acc / np.maximum(wsum, 1e-12)[:, None], 0)
    atlas = np.zeros((size, size, 3), np.uint8)
    atlas[rows, cols] = np.clip(alpha * sharp + (1 - alpha) * fallback, 0, 255).astype(np.uint8)
    on_mesh = np.zeros((size, size), np.uint8)
    on_mesh[rows, cols] = 255
    # dilate over the seams so bilinear filtering never reads black
    filled = on_mesh.copy()
    for _ in range(8):
        grown = cv2.dilate(atlas, np.ones((3, 3), np.uint8))
        ring = (cv2.dilate(filled, np.ones((3, 3), np.uint8)) > 0) & (filled == 0)
        atlas[ring] = grown[ring]
        filled[ring] = 255
    cv2.imwrite(str(fit_dir / "texture.jpg"), atlas, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # mesh with per-corner UVs: split vertices on UV seams (one output vertex per (vertex, uv) pair)
    pairs, inv = np.unique(np.stack([f.ravel(), fuv.ravel()], 1), axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(vertices=v[pairs[:, 0]], faces=inv.reshape(-1, 3), process=False)
    from PIL import Image
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv[pairs[:, 1]], material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(cv2.cvtColor(atlas, cv2.COLOR_BGR2RGB)),
            roughnessFactor=0.65, metallicFactor=0.0))
    mesh.export(fit_dir / "avatar_textured.glb")
    parts = vertex_parts(model)
    rec_out = {"version": TEXTURE_VERSION, "size": size, "texels_on_mesh": int(len(P)),
               "seen_fraction": round(float(seen.mean()), 3), "keyframes_used": len(used),
               "vertex_part": parts[pairs[:, 0]].astype(int).tolist(),
               "params": {"min_cos": MIN_COS, "power": POWER, "edge_px": EDGE_PX, "full_weight": FULL_WEIGHT, "vis_tol_m": VIS_TOL_M, "depth_tol_m": DEPTH_TOL_M},
               "source": f"{root.name}/rgb.mp4 (read only), {len(used)} keyframes",
               "note": "display only: camera colours on the fitted body shape; one pose for all keyframes"}
    out.write_text(json.dumps(rec_out), encoding="utf-8")
    return out

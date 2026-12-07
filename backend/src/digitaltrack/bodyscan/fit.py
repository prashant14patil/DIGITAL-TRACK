"""Stage 6: fit the Anny body model to the stage-5 keyframe clouds (plan: shape shared, small pose change per
frame to absorb sway). Own PyTorch optimiser (plan "Model fitting"); Anny default topology only.

Model (all frames share):
  phenotypes gender, age, muscle, weight, height, proportions (sigmoid -> [0, 1]; shape parameters, never a
  statement about the person), a uniform scale (+-max_scale), heading (yaw about +z), translation, and a base pose
  for BASE_BONES (A-pose arms, legs, spine, neck).
Per group of consecutive keyframes (`groups`), absorbing sway and arm motion between views:
  a rotation change for GROUP_BONES (upper/lower arms) and a small rigid correction (rotation about the body
  centre + translation), both with priors so they stay small.

Loss per group, over that group's points (already in the keyframe-0 floor frame from stage 5):
  scan -> model: Huber of the point-to-plane distance to the nearest model vertex (vertex normals) + a smaller
  point-to-point term; model -> scan: model vertices with scan support within `support_m` (unseen parts are not
  pulled); plus priors. Correspondences are recomputed every `reassign` iterations (KD-tree).

Orientation: the person is assumed to face the camera in keyframe 0 (capture protocol); four heading starts are
tried and the best loss wins (logged). Left/right of a near-symmetric body cannot be told from geometry alone.

Licence guard: Anny can download a NON-COMMERCIAL archive (SMPL/SMPL-X conversion). It is blocked here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

FIT_VERSION = "bodyscan-anny-fit-0.2"  # 0.2: priors 1000x weaker, model->scan term off (synthetic girth bias)
PHENOTYPES = ("gender", "age", "muscle", "weight", "height", "proportions")
BASE_BONES = ("upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R", "upperleg01.L", "upperleg01.R",
              "spine03", "neck01")
GROUP_BONES = ("upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R")


@dataclass(frozen=True)
class FitParams:
    groups: int = 9
    points_per_frame: int = 800
    iters: int = 500
    warmup_iters: int = 80
    pose_start: float = 0.15  # fraction of iters before the base pose may move
    group_start: float = 0.4  # fraction of iters before per-group changes may move
    reassign: int = 10
    lr: float = 0.02
    huber_m: float = 0.01
    support_m: float = 0.05
    w_point_to_point: float = 0.2
    w_model_to_scan: float = 0.0  # off: on synthetic Anny it biased girths ~-1 cm (with) vs -0.5 cm (without)
    # priors are relative to the data term (Huber in metres: a 2 mm residual costs ~2e-4); v0.1 used weights
    # 1000x larger and the fit came out ~2 cm small on synthetic waist / hip (pulled toward the average body)
    w_base_rot_prior: float = 2e-6
    w_group_rot_prior: float = 2e-5
    w_group_rigid_rot_prior: float = 5e-4
    w_group_rigid_t_prior: float = 0.05  # per m^2
    w_pheno_prior: float = 5e-7
    max_scale: float = 0.10
    device: str = "cpu"
    seed: int = 0


def guard_noncommercial() -> None:
    import anny.paths as ap

    def _refuse(*_a, **_k):
        raise RuntimeError("non-commercial Anny assets (SMPL/SMPL-X conversion) are not allowed in this project")

    ap.download_noncommercial_data = _refuse


def load_model(device: str = "cpu"):
    import anny
    import torch

    guard_noncommercial()
    m = anny.Anny().to(dtype=torch.float32, device=device)
    m.eval()
    return m


def _vertex_normals(v, faces):
    """(G, V, 3) unit vertex normals (area-weighted face normals)."""
    import torch
    f0, f1, f2 = v[:, faces[:, 0]], v[:, faces[:, 1]], v[:, faces[:, 2]]
    fn = torch.cross(f1 - f0, f2 - f0, dim=-1)
    n = torch.zeros_like(v)
    for k in range(3):
        n = n.index_add(1, faces[:, k], fn)
    return n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class AnnyBody:
    """Anny posed by the fit parameters; `build(theta, groups=True)` -> vertices (G, V, 3), bone heads (G, B, 3)."""

    def __init__(self, model, p: FitParams):
        import torch
        self.m, self.p = model, p
        self.faces = torch.as_tensor(np.asarray(model.faces), dtype=torch.long, device=p.device)
        labels = list(model.bone_labels)
        self.labels = labels
        self.base_idx = [labels.index(b) for b in BASE_BONES]
        self.group_idx = [labels.index(b) for b in GROUP_BONES]
        with torch.no_grad():
            out = model(pose_parameters=torch.eye(4, device=p.device).repeat(1, model.bone_count, 1, 1),
                        phenotype_kwargs={k: torch.full((1,), 0.5, device=p.device) for k in model.phenotype_labels})
        rest = out["vertices"][0].cpu().numpy()
        up = int(np.argmax(np.ptp(rest, axis=0)))
        perm = {0: [1, 2, 0], 1: [2, 0, 1], 2: [0, 1, 2]}[up]  # cyclic: keeps handedness
        self.P = torch.eye(3, device=p.device)[perm]
        heads = out["bone_poses"][0, :, :3, 3].cpu().numpy() @ self.P.cpu().numpy().T
        eyes = (heads[labels.index("eye.L")] + heads[labels.index("eye.R")]) / 2
        f = eyes[:2] - heads[labels.index("neck01")][:2]
        self.front_yaw_rest = math.atan2(f[1], f[0])  # heading of Anny's face in its rest frame (after P)

    def init_theta(self, groups: int, yaw0: float, t0) -> dict:
        import torch
        d = self.p.device
        return {"pheno": torch.zeros(len(PHENOTYPES), device=d, requires_grad=True),
                "base_rot": torch.zeros(len(BASE_BONES), 3, device=d, requires_grad=True),
                "yaw": torch.tensor(float(yaw0), device=d, requires_grad=True),
                "scale": torch.tensor(0.0, device=d, requires_grad=True),
                "t": torch.tensor([float(t0[0]), float(t0[1]), 0.0], device=d, requires_grad=True),
                "g_rot": torch.zeros(groups, len(GROUP_BONES), 3, device=d, requires_grad=True),
                "g_rigid_rot": torch.zeros(groups, 3, device=d, requires_grad=True),
                "g_rigid_t": torch.zeros(groups, 3, device=d, requires_grad=True)}

    def phenotypes(self, theta) -> dict:
        import torch
        ph = {k: torch.sigmoid(theta["pheno"][i]) for i, k in enumerate(PHENOTYPES)}
        for k in self.m.phenotype_labels:
            ph.setdefault(k, torch.tensor(0.5, device=self.p.device))
        return ph

    def build(self, theta, with_groups: bool = True):
        import roma
        import torch
        d = self.p.device
        G = theta["g_rot"].shape[0] if with_groups else 1
        ph = self.phenotypes(theta)
        eye3 = torch.eye(3, device=d).expand(G, 3, 3)
        rot = [eye3] * self.m.bone_count  # built without in-place writes (autograd)
        rb = roma.rotvec_to_rotmat(theta["base_rot"])  # (nb, 3, 3)
        for k, bi in enumerate(self.base_idx):
            rot[bi] = rb[k].expand(G, 3, 3)
        if with_groups:
            rg = roma.rotvec_to_rotmat(theta["g_rot"])  # (G, ng, 3, 3)
            for k, bi in enumerate(self.group_idx):
                rot[bi] = rot[bi] @ rg[:, k]
        r = torch.stack(rot, dim=1)  # (G, B, 3, 3)
        bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=d).expand(G, self.m.bone_count, 1, 4)
        pose = torch.cat([torch.cat([r, torch.zeros(G, self.m.bone_count, 3, 1, device=d)], dim=3), bottom], dim=2)
        out = self.m(pose_parameters=pose, phenotype_kwargs={k: v.reshape(1).expand(G) for k, v in ph.items()})
        v = out["vertices"] @ self.P.T
        b = out["bone_poses"][:, :, :3, 3] @ self.P.T
        shift = torch.zeros(3, device=d)
        shift[2] = -v[0, :, 2].min().detach()  # feet on the floor before the global transform
        v, b = v + shift, b + shift
        s = 1.0 + self.p.max_scale * torch.tanh(theta["scale"])
        c, si = torch.cos(theta["yaw"]), torch.sin(theta["yaw"])
        z, o = torch.zeros((), device=d), torch.ones((), device=d)
        rz = torch.stack([torch.stack([c, -si, z]), torch.stack([si, c, z]), torch.stack([z, z, o])])
        v = s * v @ rz.T + theta["t"]
        b = s * b @ rz.T + theta["t"]
        if with_groups:
            centre = v.detach().mean(dim=1, keepdim=True)
            rr = roma.rotvec_to_rotmat(theta["g_rigid_rot"])  # (G, 3, 3)
            v = (v - centre) @ rr.transpose(1, 2) + centre + theta["g_rigid_t"][:, None]
            b = (b - centre) @ rr.transpose(1, 2) + centre + theta["g_rigid_t"][:, None]
        return v, b, ph, s


def fit(frames: list[np.ndarray], camera_xy, p: FitParams | None = None, model=None, log=print) -> dict:
    """`frames`: per keyframe (angular order) an (N, 3) point array in the keyframe-0 floor frame (z up, metres).
    `camera_xy`: camera position in that frame (the floor-frame origin is below the camera)."""
    import torch
    from scipy.spatial import cKDTree

    p = p or FitParams()
    torch.manual_seed(p.seed)
    rng = np.random.default_rng(p.seed)
    model = model or load_model(p.device)
    body = AnnyBody(model, p)
    G = max(1, min(p.groups, len(frames)))
    groups = [list(g) for g in np.array_split(np.arange(len(frames)), G)]
    pts = []
    for g in groups:
        q = np.concatenate([frames[k][rng.choice(len(frames[k]), min(p.points_per_frame, len(frames[k])),
                                                 replace=False)] for k in g])
        pts.append(q)
    pts_t = [torch.tensor(q, dtype=torch.float32, device=p.device) for q in pts]
    trees = [cKDTree(q) for q in pts]
    allp = np.concatenate(pts)
    h = float(np.percentile(allp[:, 2], 99.5))
    mid = allp[(allp[:, 2] > 0.3 * h) & (allp[:, 2] < 0.7 * h)]
    centre_xy = np.median(mid[:, :2], axis=0)
    to_cam = np.asarray(camera_xy, float)[:2] - centre_xy
    yaw_face_cam = math.atan2(to_cam[1], to_cam[0]) - body.front_yaw_rest

    def hub(x):
        a = x.abs()
        return torch.where(a < p.huber_m, 0.5 * a ** 2 / p.huber_m, a - 0.5 * p.huber_m)

    def assign(v_np):
        out = []
        for g in range(G):
            tm = cKDTree(v_np[g])
            _, i_s2m = tm.query(pts[g])
            dist, i_m2s = trees[g].query(v_np[g])
            keep = dist < p.support_m
            out.append((torch.tensor(i_s2m, device=p.device), torch.tensor(i_m2s[keep], device=p.device),
                        torch.tensor(np.nonzero(keep)[0], device=p.device)))
        return out

    def loss_fn(theta, a):
        v, _, _, _ = body.build(theta)
        n = _vertex_normals(v, body.faces)
        tot = 0.0
        for g in range(G):
            i_s2m, i_m2s, keep = a[g]
            dv = pts_t[g] - v[g, i_s2m]
            l_pl = hub((dv * n[g, i_s2m]).sum(-1)).mean()
            l_pp = hub(dv.norm(dim=-1)).mean()
            l_m2s = hub((v[g, keep] - pts_t[g][i_m2s]).norm(dim=-1)).mean() if len(keep) else 0.0
            tot = tot + l_pl + p.w_point_to_point * l_pp + p.w_model_to_scan * l_m2s
        loss = tot / G
        loss = loss + p.w_base_rot_prior * (theta["base_rot"] ** 2).sum()
        loss = loss + p.w_group_rot_prior * (theta["g_rot"] ** 2).sum() / G
        loss = loss + p.w_group_rigid_rot_prior * (theta["g_rigid_rot"] ** 2).sum() / G
        loss = loss + p.w_group_rigid_t_prior * (theta["g_rigid_t"] ** 2).sum() / G
        loss = loss + p.w_pheno_prior * (theta["pheno"] ** 2).sum()
        return loss

    frozen_until = {"base_rot": p.pose_start, "g_rot": p.group_start, "g_rigid_rot": p.group_start,
                    "g_rigid_t": p.group_start}

    def run(yaw0, iters, total):
        theta = body.init_theta(G, yaw0, centre_xy)
        opt = torch.optim.Adam(theta.values(), lr=p.lr)
        loss = None
        for it in range(iters):
            if it % p.reassign == 0:
                with torch.no_grad():
                    v, *_ = body.build(theta)
                a = assign(v.cpu().numpy())
            opt.zero_grad()
            loss = loss_fn(theta, a)
            loss.backward()
            for k, frac in frozen_until.items():
                if it < frac * total:
                    theta[k].grad = None
            opt.step()
        return theta, float(loss.detach())

    starts = []
    for k in range(4):
        yaw0 = yaw_face_cam + k * math.pi / 2
        _, loss = run(yaw0, p.warmup_iters, p.iters)
        starts.append({"yaw_deg": round(math.degrees(yaw0) % 360, 1), "faces_camera_at_kf0": k == 0,
                       "loss": round(loss, 6)})
        log(f"stage 6: heading start {k}: loss {loss:.5f}")
    best = min(range(4), key=lambda k: starts[k]["loss"])
    theta, loss = run(yaw_face_cam + best * math.pi / 2, p.iters, p.iters)
    log(f"stage 6: fitted, loss {loss:.5f}")

    with torch.no_grad():
        vg, _, ph, s = body.build(theta)
        vn, bn, _, _ = body.build(theta, with_groups=False)
    vg, vn, bn = vg.cpu().numpy().astype(np.float64), vn[0].cpu().numpy().astype(np.float64), bn[0].cpu().numpy()
    faces = body.faces.cpu().numpy()

    # residual: every group's points to that group's posed body
    import open3d as o3d
    res = []
    for g in range(G):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(vg[g].astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
        res.append(sc.compute_distance(o3d.core.Tensor(pts[g].astype(np.float32))).numpy())
    resid = np.concatenate(res)
    allz = np.concatenate(pts)[:, 2]
    report = {
        "fit_version": FIT_VERSION, "params": asdict(p), "groups": [[int(k) for k in g] for g in groups],
        "loss": loss,
        "heading_starts": starts, "chosen_start": best,
        "heading_note": "keyframe 0 assumed to face the camera (protocol); chosen = lowest loss",
        "phenotypes": {k: round(float(ph[k]), 4) for k in PHENOTYPES},
        "phenotype_note": "Anny shape parameters fitted to geometry; not the person's sex, age or composition",
        "scale": round(float(s), 4),
        "group_arm_change_deg": [[round(float(np.degrees(np.linalg.norm(r))), 1) for r in g]
                                 for g in theta["g_rot"].detach().cpu().numpy()],
        "group_rigid_rot_deg": [round(float(np.degrees(np.linalg.norm(r))), 2)
                                for r in theta["g_rigid_rot"].detach().cpu().numpy()],
        "group_rigid_t_mm": [round(float(np.linalg.norm(t)) * 1000, 1)
                             for t in theta["g_rigid_t"].detach().cpu().numpy()],
        "residual_scan_to_body_mm": {"median": round(float(np.median(resid)) * 1000, 2),
                                     "p95": round(float(np.percentile(resid, 95)) * 1000, 2),
                                     "rms": round(float(np.sqrt(np.mean(resid ** 2))) * 1000, 2),
                                     "points": int(len(resid))},
    }
    return {"report": report, "vertices": vn, "faces": faces, "bones": {b: bn[i] for i, b in enumerate(body.labels)},
            "group_vertices": vg, "points": pts, "residual_points": np.stack([allz, resid], axis=1)}

"""Stage 4: masked depth pixels -> one partial point cloud per keyframe, in the floor frame (z up, metres).

Points come straight from the depth pixels and the depth intrinsics (stage 3 already computed them); this stage
only adds colours (optional, from the RGB frame) and normals, estimated from neighbours and oriented toward the camera (the side that was seen), which keeps
them pointing out of the body after the clouds are rotated in stage 5.

Each cloud also gets a registration target: the same points with the silhouette eroded by `target_erode_px`
pixels. Source points beyond the target's edge then find no partner instead of snapping onto the edge, which
otherwise biases every ICP step toward too little rotation (boundary bias); silhouette pixels are also the
noisiest LiDAR depth. The full cloud is what gets fused.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d

from .segment import Floor, SubjectPixels


@dataclass(frozen=True)
class CloudParams:
    normal_radius_m: float = 0.04
    normal_max_nn: int = 30
    target_erode_px: int = 0  # registration target = silhouette eroded by this many px (0 = off; a 0-5 px sweep
    #                           on 2026-12-07 showed no consistent gain on synthetic or real data)


@dataclass
class PartialCloud:
    view_index: int
    timestamp_s: float | None
    cloud: o3d.geometry.PointCloud  # floor frame, with normals
    camera_floor: np.ndarray  # camera centre in the floor frame
    target: o3d.geometry.PointCloud | None = None  # eroded-silhouette copy used when this cloud is an ICP target
    features: object | None = None  # rgbd.track.ViewFeatures (RGB SIFT lifted by depth, floor frame) or None


def make_cloud(subject: SubjectPixels, floor: Floor, timestamp_s: float | None,
               p: CloudParams | None = None, rgb: np.ndarray | None = None) -> PartialCloud:
    """`rgb`: optional BGR image resized to the depth image size (Stray RGB and depth come from the same ARKit
    frame and share the scaled intrinsics); gives each point its colour, used by coloured ICP in stage 5."""
    p = p or CloudParams()
    cam = floor.floor_from_cam[:3, 3].copy()
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(subject.points_floor))
    if rgb is not None:
        if rgb.shape[:2] != subject.mask.shape:
            raise ValueError(f"rgb {rgb.shape[:2]} != depth {subject.mask.shape}; resize to the depth size first")
        pc.colors = o3d.utility.Vector3dVector(rgb[subject.mask][:, ::-1].astype(np.float64) / 255.0)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=p.normal_radius_m, max_nn=p.normal_max_nn))
    pc.orient_normals_towards_camera_location(cam)
    target = None
    if p.target_erode_px > 0:
        import cv2
        k = 2 * p.target_erode_px + 1
        er = cv2.erode(subject.mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        keep = np.nonzero(er[np.nonzero(subject.mask)])[0]
        if len(keep) >= 100:
            target = pc.select_by_index(keep)
    return PartialCloud(subject.view_index, timestamp_s, pc, cam, target)


def save_cloud(path, pc: o3d.geometry.PointCloud) -> None:
    if not o3d.io.write_point_cloud(str(path), pc):
        raise OSError(f"could not write {path}")

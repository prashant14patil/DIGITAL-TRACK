"""Which way the person faces, from the RGB video: frontal faces in the keyframes (stage-6 heading hint).

Geometry alone hardly tells a body's front from its back (stage 6 logs the heading as ambiguous when the best two
starts are within 2 % in loss). A frontal face is visible only when the person faces the camera, so for every
keyframe with a frontal face the body's front points at that keyframe's camera position. The front direction is the
circular mean of those camera directions (in the keyframe-0 floor frame, after the stage-5 poses).

Detector: OpenCV Haar frontal-face cascade (bundled with opencv-python; Intel open-source licence, BSD-style),
searched in the upper half of the upright image. Only frontal detections are used: the profile cascade fired on
back views of the 2026-12-01 recording.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

FACING_VERSION = "bodyscan-facing-0.1"


def _upright_code(up_cam):
    """cv2 rotation that turns the image so that gravity-up points to the top (None if already upright)."""
    import cv2
    up = np.asarray(up_cam, float)
    ax = int(np.argmax(np.abs(up[:2])))
    s = int(np.sign(up[ax]))
    return {(0, -1): cv2.ROTATE_90_CLOCKWISE, (0, 1): cv2.ROTATE_90_COUNTERCLOCKWISE,
            (1, 1): cv2.ROTATE_180, (1, -1): None}[(ax, s)]


def face_front(run_dir: str | Path, log5: dict, centre_xy, min_faces: int = 2) -> dict:
    """{"front_deg" or None, "keyframes_with_face", ...}. Reads the original recording (read only)."""
    import cv2

    from ..rgbd.stray import iter_rgb_frames, load_stray

    out: dict = {"version": FACING_VERSION, "front_deg": None, "detector": "opencv haarcascade_frontalface_default"}
    root = Path(log5["input"]["recording"])
    if not (root / "rgb.mp4").is_file():
        out["reason"] = "recording or rgb.mp4 not available"
        return out
    rec = load_stray(root, target_fps=log5["params"]["target_fps"])
    by_index = {v.index: v for v in rec.views}
    vidx = log5["stages"]["4_clouds"]["view_index"]
    poses = [np.array(t) for t in log5["stages"]["5_fusion"]["poses"]]
    frames = {by_index[v].source["frame"]: k for k, v in enumerate(vidx)}
    code = _upright_code(log5["stray"]["gravity_up_camera"])
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    hits = []
    for n, img in iter_rgb_frames(root, sorted(frames), (960, 720)):
        k = frames[n]
        if code is not None:
            img = cv2.rotate(img, code)
        g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        faces = det.detectMultiScale(g[: g.shape[0] // 2], 1.1, 6, minSize=(30, 30))
        if len(faces):
            cam = poses[k][:2, 3]  # camera is above the keyframe frame's origin
            d = cam - np.asarray(centre_xy, float)
            hits.append({"keyframe": k, "camera_dir_deg": round(math.degrees(math.atan2(d[1], d[0])), 1)})
    out["keyframes_with_face"] = hits
    out["keyframes"] = len(vidx)
    if len(hits) < min_faces:
        out["reason"] = f"frontal face in {len(hits)} keyframes (< {min_faces})"
        return out
    a = np.radians([h["camera_dir_deg"] for h in hits])
    c, s = np.cos(a).mean(), np.sin(a).mean()
    out["front_deg"] = round(math.degrees(math.atan2(s, c)), 1)
    out["spread"] = round(float(1 - math.hypot(c, s)), 3)  # circular variance: 0 = all faces at one direction
    return out

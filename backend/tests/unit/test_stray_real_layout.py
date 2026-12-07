"""Stray Scanner loader against the layout of a REAL export (fixtures/stray_real_layout).

The fixture holds the first 6 frames of a real empty-scene recording (2026-11-25, fixed iPad, portrait, no person),
copied verbatim: depth/ and confidence/ PNGs, the first odometry.csv and imu.csv rows, camera_matrix.csv.
rgb.mp4 is not stored (videos are git-ignored); each test builds a clip with the same container structure as
the real file: 1920x1440 HEVC, 60 fps, first packet at PTS -1/60 s hidden by an MP4 edit list. Frame k of the
clip is flat grey 20 + 40 k, so the decoded frame identifies the packet.

What these tests lock in was measured on the real exports of 2026-11-25 and 2026-12-01 (see docs/architecture.md):
frame sync (odometry row = depth file = confidence file = rgb.mp4 packet, hidden packet included), depth uint16 mm,
confidence 0..2, intrinsics given for the rgb.mp4 size and scaled to depth, IMU vertical, ARKit pose convention.
"""

from __future__ import annotations

import csv
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from digitaltrack.ingest.video import find_tool
from digitaltrack.rgbd.segment import SegmentParams, estimate_floor
from digitaltrack.rgbd.stray import imu_gravity_up_camera, iter_rgb_frames, load_stray

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "stray_real_layout"
N_FRAMES = 6
RGB_W, RGB_H = 1920, 1440


def _angle_deg(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def _write_hidden_first_frame_clip(path: Path) -> None:
    try:
        ffmpeg = find_tool("ffmpeg")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"ffmpeg not available: {e}")
    raw = b"".join(np.full((RGB_H, RGB_W, 3), 20 + 40 * k, np.uint8).tobytes() for k in range(N_FRAMES))
    subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{RGB_W}x{RGB_H}",
                    "-r", "60", "-i", "pipe:0", "-c:v", "libx265", "-x265-params", "log-level=error:bframes=0",
                    "-pix_fmt", "yuv420p", "-output_ts_offset", f"{-1 / 60}", str(path)], input=raw, check=True)


@pytest.fixture(scope="module")
def recording(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("stray") / "rec"
    shutil.copytree(FIXTURE, root)
    _write_hidden_first_frame_clip(root / "rgb.mp4")
    return root


def test_fixture_clip_has_the_real_container_structure(recording):
    """Guard for the test itself: first packet hidden by the edit list, which OpenCV skips (as on the real file)."""
    out = subprocess.run([find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "packet=pts_time", "-of", "csv=p=0", str(recording / "rgb.mp4")],
                         capture_output=True, text=True, check=True).stdout.split()
    pts = sorted(float(x.strip(",")) for x in out)
    assert len(pts) == N_FRAMES and pts[0] == pytest.approx(-1 / 60, abs=1e-3)
    cap = cv2.VideoCapture(str(recording / "rgb.mp4"))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    assert n == N_FRAMES - 1


def test_frame_sync_odometry_depth_confidence(recording):
    with open(recording / "odometry.csv", newline="", encoding="utf-8") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    frames = [int(r["frame"]) for r in rows]
    assert frames == list(range(N_FRAMES))
    assert sorted(int(p.stem) for p in (recording / "depth").glob("*.png")) == frames
    assert sorted(int(p.stem) for p in (recording / "confidence").glob("*.png")) == frames
    # real header carries two empty distortion columns; the loader must accept them
    assert {"distortion_center_x", "distortion_center_y"} <= set(rows[0])
    rec = load_stray(recording, target_fps=1000)
    assert [v.source["frame"] for v in rec.views] == frames
    assert rec.info["rows_without_depth"] == 0


def test_iter_rgb_frames_counts_the_hidden_first_packet(recording):
    """RGB frame n must be packet n (the one stored with depth/n): the hidden first packet counts as frame 0."""
    got = dict(iter_rgb_frames(recording, range(N_FRAMES)))
    assert sorted(got) == list(range(N_FRAMES))
    for k, img in got.items():
        assert img.shape == (RGB_H, RGB_W, 3)
        assert abs(float(img.mean()) - (20 + 40 * k)) < 8, f"frame {k} decoded as another packet"
    small = dict(iter_rgb_frames(recording, [0, 5], size=(256, 192)))
    assert small[0].shape == (192, 256, 3) and abs(float(small[5].mean()) - 220) < 8


def test_depth_is_uint16_millimetres_and_confidence_0_to_2(recording):
    rec = load_stray(recording, target_fps=1000)
    for v in rec.views:
        raw = cv2.imread(str(recording / "depth" / f"{v.source['frame']:06d}.png"), cv2.IMREAD_UNCHANGED)
        assert raw.dtype == np.uint16 and raw.shape == (192, 256)
        np.testing.assert_array_equal(v.depth_m, raw.astype(np.float32) * np.float32(0.001))
        conf = cv2.imread(str(recording / "confidence" / f"{v.source['frame']:06d}.png"), cv2.IMREAD_UNCHANGED)
        assert conf.dtype == np.uint8 and set(np.unique(conf)) <= {0, 1, 2}
        np.testing.assert_array_equal(v.confidence, conf)
    # the empty scene is a room seen from ~2-3 m: metres, not mm or cm
    d = rec.views[0].depth_m
    assert 1.8 < float(np.median(d[d > 0])) < 3.5


def test_intrinsics_from_odometry_scaled_from_rgb_to_depth(recording):
    rec = load_stray(recording, target_fps=1000)
    assert rec.info["rgb_size"] == [RGB_W, RGB_H] and rec.info["depth_size"] == [256, 192]
    assert rec.info["intrinsics_source"] == "odometry.csv per-frame"
    with open(recording / "odometry.csv", newline="", encoding="utf-8") as f:
        r0 = {k.strip(): v.strip() for k, v in next(csv.DictReader(f)).items()}
    s = 256 / RGB_W
    k = rec.views[0].intrinsics
    assert (k.width, k.height) == (256, 192)
    for got, key in ((k.fx, "fx"), (k.fy, "fy"), (k.cx, "cx"), (k.cy, "cy")):
        assert got == pytest.approx(float(r0[key]) * s, rel=1e-9)
    # camera_matrix.csv (fallback) agrees with the per-frame values to well under a pixel
    km = np.loadtxt(recording / "camera_matrix.csv", delimiter=",")
    assert km[0, 0] == pytest.approx(float(r0["fx"]), abs=0.5) and km[1, 2] == pytest.approx(float(r0["cy"]), abs=0.5)


def test_imu_vertical_matches_the_depth_floor_plane(recording):
    """IMU up (portrait iPad: image left) agrees with the floor plane fitted to the real depth."""
    up, info = imu_gravity_up_camera(recording)
    assert 0.99 < info["mean_g"] < 1.02
    assert up[0] < -0.99  # portrait, device top = image left
    rec = load_stray(recording, target_fps=1000)
    floor = estimate_floor(rec.views, SegmentParams(), source="background_views", up_hint=tuple(up), gravity=True)
    assert _angle_deg(floor.plane.normal, up) < 3.0  # measured 1.95 deg on this fixture


def test_arkit_pose_convention_camera_to_world_opencv_axes(recording):
    """odometry quaternion = camera-to-world rotation of an OpenCV-axis camera in a +Y-up world, so up in the camera
    frame is R.T @ (0, 1, 0) with NO extra axis flip. On this fixture that agrees with the IMU to 0.12 deg; the old
    diag(1, -1, -1) flip was 5.1 deg off (and 5.2-11.6 deg on all 8 real exports)."""
    up_imu, _ = imu_gravity_up_camera(recording)
    rec = load_stray(recording, target_fps=1000)
    rec_floor = estimate_floor(rec.views, SegmentParams(), source="background_views", up_hint=tuple(up_imu),
                               gravity=True)
    for v in rec.views:
        assert v.up_camera is not None
        assert _angle_deg(v.up_camera, up_imu) < 1.0
        assert _angle_deg(v.up_camera, rec_floor.plane.normal) < 3.0
    assert rec.info["held"].startswith("portrait")
    assert rec.info["ipad_moved_m"] < 0.01

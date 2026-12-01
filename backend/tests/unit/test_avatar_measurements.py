"""Scan measurement cards: values/status copied unchanged; side_pos/side_neg -> left/right from the start direction."""

import json

import numpy as np
import pytest

from digitaltrack.experimental.avatar_measurements import scan_measurement_cards


def _run(tmp_path, lat, floor_from_camera):
    bm = {
        "definition_version": "d", "algorithm_version": "a", "source_method": "rgbd_tracked_tsdf",
        "scale_uncertainty": "not quantified", "status": "unreliable", "flags": [], "lateral_axis_xy": lat,
        "measurements": [
            {"name": "height_floor_to_head_top", "value": 1.75, "unit": "m", "status": "measured", "reasons": []},
            {"name": "chest_circumference", "value": 0.95, "unit": "m", "status": "unreliable", "reasons": ["x"]},
            {"name": "thigh_circumference_side_pos", "value": 0.55, "unit": "m", "status": "estimated", "reasons": []},
            {"name": "thigh_circumference_side_neg", "value": None, "unit": "m", "status": "unavailable",
             "reasons": ["merged legs"]},
        ],
    }
    (tmp_path / "body_measurements.json").write_text(json.dumps(bm))
    if floor_from_camera is not None:
        (tmp_path / "run_log.json").write_text(json.dumps({"floor_from_camera": floor_from_camera}))
    return tmp_path


def _camera_looking_along(forward_xy):
    """floor_from_camera whose optical axis (camera +z) points along `forward_xy` (horizontal)."""
    f = np.array([*forward_xy, 0.0]) / np.linalg.norm(forward_xy)
    down = np.array([0.0, 0.0, -1.0])
    right = np.cross(down, f)
    t = np.eye(4)
    t[:3, :3] = np.stack([right, down, f], 1)  # columns: camera x (right), y (down), z (forward)
    return t.tolist()


def test_values_and_status_copied_unchanged(tmp_path):
    c = scan_measurement_cards(_run(tmp_path, [1.0, 0.0], _camera_looking_along([0.0, 1.0])))
    chest = c["regions"]["trunk"][0]
    assert chest["value_m"] == 0.95 and chest["status"] == "unreliable" and chest["reasons"] == ["x"]
    assert c["height"]["value_m"] == 1.75 and c["scale_uncertainty"] == "not quantified"


@pytest.mark.parametrize("forward, pos_is", [([0.0, 1.0], "left_leg"), ([0.0, -1.0], "right_leg")])
def test_side_assignment_from_start_direction(tmp_path, forward, pos_is):
    # camera looks along +Y (Z up): camera right = +X; the subject faces the camera, so subject's left = camera
    # right = +X. side_pos (+X along lat) is then the subject's LEFT. Looking along -Y flips it.
    c = scan_measurement_cards(_run(tmp_path, [1.0, 0.0], _camera_looking_along(forward)))
    other = "left_leg" if pos_is == "right_leg" else "right_leg"
    assert c["regions"][pos_is][0]["value_m"] == 0.55
    assert c["regions"][other][0]["status"] == "unavailable" and c["regions"][other][0]["value_m"] is None


def test_no_run_log_leaves_limbs_unassigned(tmp_path):
    c = scan_measurement_cards(_run(tmp_path, [1.0, 0.0], None))
    assert not c["regions"]["left_leg"] and not c["regions"]["right_leg"]
    assert len(c["unassigned"]) == 2 and "not assigned" in c["left_right"]

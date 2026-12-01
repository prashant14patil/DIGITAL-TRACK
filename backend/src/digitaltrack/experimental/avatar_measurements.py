"""Scan measurements arranged per avatar region (trunk, arms, legs) for the Body avatar cards.

Nothing is computed here: every value, status and reason is copied unchanged from the run's
body_measurements.json (measured on the raw fused mesh, never on the display/template avatar). The only addition
is the left/right assignment of `side_pos` / `side_neg` limbs, from the start direction logged in run_log.json
(same assumption as the avatar: the subject faced the iPad at the start).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LABELS = {
    "height_floor_to_head_top": "Height",
    "chest_circumference": "Chest",
    "waist_circumference": "Waist",
    "hip_circumference": "Hip",
    "upper_arm_circumference": "Upper arm",
    "thigh_circumference": "Thigh",
}
REGION_OF = {"chest_circumference": "trunk", "waist_circumference": "trunk", "hip_circumference": "trunk",
             "upper_arm_circumference": "arm", "thigh_circumference": "leg"}


def _left_sign(run: Path, lat: list | None) -> tuple[int | None, str]:
    """+1 if `side_pos` is the subject's left, -1 if `side_neg` is, None if it cannot be told."""
    log_p = run / "run_log.json"
    if lat is None or not log_p.is_file():
        return None, "left/right not assigned: no lateral axis or no run log"
    log = json.loads(log_p.read_text(encoding="utf-8"))
    if "floor_from_camera" not in log:
        return None, "left/right not assigned: run_log.json has no floor_from_camera"
    forward = np.asarray(log["floor_from_camera"], float)[:3, :3] @ np.array([0.0, 0.0, 1.0])
    forward[2] = 0.0
    if np.linalg.norm(forward) < 0.2:
        return None, "left/right not assigned: camera looks almost straight down"
    right = np.cross([0.0, 0.0, -1.0], forward / np.linalg.norm(forward))  # camera right = subject's left
    d = float(right[:2] @ np.asarray(lat, float)[:2])
    if abs(d) < 0.3:
        return None, "left/right not assigned: lateral axis is nearly along the viewing direction"
    return (1 if d > 0 else -1), "left/right from the start direction (assumes the subject faced the iPad at the start)"


def scan_measurement_cards(run_dir: str | Path) -> dict:
    run = Path(run_dir)
    p = run / "body_measurements.json"
    if not p.is_file():
        raise FileNotFoundError("this run has no body_measurements.json")
    bm = json.loads(p.read_text(encoding="utf-8"))
    sign, lr_note = _left_sign(run, bm.get("lateral_axis_xy"))
    side_name = {}
    if sign is not None:
        side_name = {"side_pos": "left" if sign > 0 else "right", "side_neg": "right" if sign > 0 else "left"}

    regions: dict[str, list] = {"trunk": [], "left_arm": [], "right_arm": [], "left_leg": [], "right_leg": []}
    unassigned, height = [], None
    for m in bm.get("measurements", []):
        name = m["name"]
        base, side = name, None
        for tag in ("_side_pos", "_side_neg", "_left", "_right"):
            if name.endswith(tag):
                base, side = name[: -len(tag)], tag[1:]
        item = {"name": name, "label": LABELS.get(base, base), "value_m": m.get("value"), "unit": m.get("unit", "m"),
                "status": m.get("status", "unavailable"), "reasons": m.get("reasons", []),
                "level_z_m": m.get("level_z"), "definition_version": m.get("definition_version"),
                "algorithm_version": m.get("algorithm_version")}
        if base == "height_floor_to_head_top":
            height = item
            continue
        region = REGION_OF.get(base)
        if region == "trunk":
            regions["trunk"].append(item)
        elif region in ("arm", "leg"):
            lr = side if side in ("left", "right") else side_name.get(side)
            if lr is None:
                unassigned.append(item)
            else:
                regions[f"{lr}_{region}"].append(item)
        else:
            unassigned.append(item)
    return {
        "source": "body_measurements.json (raw fused mesh; nothing measured from the avatar)",
        "source_method": bm.get("source_method"),
        "definition_version": bm.get("definition_version"),
        "algorithm_version": bm.get("algorithm_version"),
        "scale_uncertainty": bm.get("scale_uncertainty"),
        "scan_status": bm.get("status"),
        "flags": bm.get("flags", []),
        "left_right": lr_note,
        "height": height,
        "regions": regions,
        "unassigned": unassigned,
    }

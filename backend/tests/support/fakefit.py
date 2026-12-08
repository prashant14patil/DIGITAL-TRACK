"""A minimal fit folder (a box 'body', hand-made measurements) for report and API tests. Not real data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def fake_fit(parent, run="run_X", fit="fit_X"):
    """A minimal fit folder: a box 'body' with the bones the report needs, plus measurements and run log."""
    run = Path(parent) / run
    fit = run / fit
    fit.mkdir(parents=True)
    import trimesh
    box = trimesh.creation.box(extents=(0.3, 0.2, 1.7))
    box.apply_translation((0, 0, 0.85))
    names = np.array(["eye.L", "eye.R", "neck01"])
    heads = np.array([[0.03, 0.08, 1.6], [-0.03, 0.08, 1.6], [0.0, 0.0, 1.5]])
    box.export(fit / "avatar.ply")
    np.savez(fit / "fit_state.npz", vertices=box.vertices, faces=box.faces, bone_names=names, bone_heads=heads,
             residual_points=np.zeros((1, 2)))
    m = {"definitions": "bodyscan-girths-0.2", "scale_validated": False, "height_of_fitted_body_m": 1.7,
         "girths": {"waist": {"value_m": 0.9181, "height_m": 1.01, "reliability": "not reliable",
                              "flags": ["scale not validated", "scan has doubled surfaces"]},
                    "hip": {"value_m": None, "reason": "no loop", "flags": ["not computed"],
                            "reliability": "not reliable"}},
         "volumes": {"definitions": "v", "parts": {"trunk": {"value_l": 36.1}, "left_leg": {"value_l": 11.3}},
                     "total_l": 69.6, "notes": ["geometry only"], "reliability": "not reliable", "flags": ["x"]},
         "posture": {"definitions": "p", "indicators": {"head_forward_cm": {"value": 2.1, "sign": "positive = fwd"}},
                     "not_measured": {"knee alignment": "not free"}, "notes": ["wellness screening only"],
                     "reliability": "not reliable", "flags": []}}
    (fit / "measurements.json").write_text(json.dumps(m), encoding="utf-8")
    log = {"status": "warn", "input": {"recording": "C:/x/rec01", "sha256": {"rgb.mp4": "ab"}}}
    (run / "run_log.json").write_text(json.dumps(log), encoding="utf-8")
    return fit

"""digitaltrack.bodyscan.validate: scan vs tape and repeatability, on hand-made measurements (no real data)."""

from __future__ import annotations

import json

import pytest

from digitaltrack.bodyscan.validate import read_sheet, run_validation


def _fit(tmp_path, name, waist_m, total_l, head_deg, rel="ok"):
    d = tmp_path / name
    d.mkdir()
    m = {"girths": {"waist": {"value_m": waist_m, "reliability": rel, "flags": []},
                    "hip": {"value_m": None, "reliability": "not reliable"},
                    "chest": {"value_m": 0.95, "reliability": "not reliable"}},
         "height_of_fitted_body_m": 1.70,
         "volumes": {"parts": {"trunk": {"value_l": total_l / 2}}, "total_l": total_l},
         "posture": {"indicators": {"head_forward_angle_deg": {"value": head_deg}}}}
    (d / "measurements.json").write_text(json.dumps(m), encoding="utf-8")


def test_sheet_and_validation(tmp_path):
    _fit(tmp_path, "a1", 0.820, 70.0, 4.0)
    _fit(tmp_path, "a2", 0.824, 70.4, 8.0)
    _fit(tmp_path, "b1", 0.900, 80.0, 5.0, rel="not reliable")
    sheet = read_sheet("subject,scan,fit_dir,waist_1,waist_2,hip_1,height_mm\n"
                       "A,a-s1,a1,810,814,,1710\nA,a-s2,a2,812,812,,1710\nB,b-s1,b1,890,,1000,\n"
                       "C,c-s1,missing,800,,,\n")
    assert sheet[0]["tape_mm"] == {"waist": [810.0, 814.0]} and sheet[2]["height_mm"] is None
    s = run_validation(sheet, tmp_path / "out", base=tmp_path)
    assert [e["scan"] for e in s["excluded_scans"]] == ["c-s1"]
    w = s["accuracy_all_scans"]["measurements"]["waist"]
    assert w["n_compared"] == 3 and w["bias_mm"] == pytest.approx((8 + 12 + 10) / 3)
    assert s["accuracy_reliable_only"]["measurements"]["waist"]["n_compared"] == 2  # B's waist was not reliable
    assert s["accuracy_all_scans"]["measurements"]["hip"]["n_compared"] == 0  # no scan value
    h = s["accuracy_all_scans"]["measurements"]["height (fitted vs stadiometer)"]
    assert h["n_compared"] == 2 and h["bias_mm"] == pytest.approx(-10)
    r = s["repeatability_no_tape"]
    assert r["volume total (L)"]["repeat_subjects"] == 1 and r["volume total (L)"]["within_subject_sd"] == pytest.approx(0.283, abs=1e-3)
    assert r["posture head_forward_angle_deg"]["sdc95"] == pytest.approx(1.96 * 2 ** 0.5 * 2 ** 1.5, abs=1e-2)
    assert (tmp_path / "out" / "validation_report.md").read_text(encoding="utf-8").count("|") > 20


def test_sheet_errors():
    with pytest.raises(ValueError, match="fit_dir"):
        read_sheet("subject,scan,fit_dir\nA,a1,\n")
    with pytest.raises(ValueError, match="no rows"):
        read_sheet("subject,scan,fit_dir\n")

"""Stage 8 (digitaltrack.bodyscan.report): scan + BCM report. BCM values below are TEST values, not a real export."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("cv2")

from digitaltrack.bodyscan.report import CLAIMS, load_bcm, write_report  # noqa: E402
from support.fakefit import fake_fit  # noqa: E402

CSV = ("Date,Weight (kg),Body Fat (%),Muscle Mass (kg)\n"
       "2026-12-01,70.0,20.0,52.0\n"
       "2026-11-20,71.5,21.0,52.5\n")


def _fit_dir(tmp_path):
    return fake_fit(tmp_path)


def test_load_bcm_needs_a_date_when_several(tmp_path):
    f = tmp_path / "bcm.csv"
    f.write_text(CSV, encoding="utf-8")
    with pytest.raises(ValueError, match="--bcm-date"):
        load_bcm(f)
    b = load_bcm(f, "2026-11-20")
    assert b["reading"]["weight_kg"] == 71.5 and b["reading"]["body_fat_pct"] == 21.0  # as in the file
    assert len(b["source"]["sha256"]) == 64
    with pytest.raises(ValueError, match="no readable"):
        load_bcm(f, "2025-01-01")


def test_load_bcm_json(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"date": "2026-12-01", "weight_kg": 70, "body_fat_pct": 20, "muscle_kg": 52}))
    assert load_bcm(f)["reading"]["muscle_kg"] == 52


def test_report_joins_scan_and_bcm(tmp_path):
    fit = _fit_dir(tmp_path)
    f = tmp_path / "bcm.csv"
    f.write_text(CSV, encoding="utf-8")
    out = write_report(fit, bcm_path=f, bcm_date="2026-11-20", subject_id="S001", scan_date="2026-12-01",
                       out=tmp_path / "rep")
    rec = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rec["scan"]["girths"]["waist"]["value_cm"] == 91.8
    assert rec["scan"]["girths"]["hip"]["value_cm"] is None
    assert rec["bcm"]["reading"]["weight_kg"] == 71.5
    assert rec["pairing"]["days_between_scan_and_bcm"] == 11 and rec["pairing"]["warning"]
    assert rec["claims"] == CLAIMS
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in html and "91.8 cm" in html and "71.5 kg" in html
    assert "not reliable" in html and "11 day(s)" in html
    assert "69.60 L" in html and "+2.1 cm" in html and "knee alignment" in html and "not a diagnosis" in html
    # geometry never turns into composition: no fat/muscle figure other than the BCM's own
    assert set(rec["scan"]) .isdisjoint({"body_fat_pct", "muscle_kg", "fat_mass_kg"})


def test_report_without_bcm(tmp_path):
    out = write_report(_fit_dir(tmp_path), out=tmp_path / "rep")
    rec = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rec["bcm"] is None and rec["pairing"] is None
    assert "No BCM reading" in (out / "report.html").read_text(encoding="utf-8")

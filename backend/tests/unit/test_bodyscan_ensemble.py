"""Median of K processing runs (digitaltrack.bodyscan.ensemble): combining member fits and the reported numbers.
Member fits are fake folders (tests/support/fakefit.py) with hand-set measurements."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("trimesh")

from digitaltrack.bodyscan.ensemble import SPREAD_LIMITS, combine, reported_measurements  # noqa: E402
from support.fakefit import fake_fit  # noqa: E402


def _members(tmp_path, waists, vols, heads):
    out = []
    for i, (w, v, h) in enumerate(zip(waists, vols, heads)):
        d = fake_fit(tmp_path, f"run_2026120{i}T100000Z", "fit_20261208T100000Z")
        m = json.loads((d / "measurements.json").read_text())
        m["girths"]["waist"]["value_m"] = w
        m["volumes"]["total_l"] = v
        m["volumes"]["parts"]["trunk"]["value_l"] = v / 2
        m["posture"]["indicators"]["head_forward_cm"]["value"] = h
        (d / "measurements.json").write_text(json.dumps(m))
        out.append(d)
    return out


def _write_ensemble(rep, ens, k, members):
    doc = {"version": "t", "k": k, "members": members, "succeeded": sum(1 for m in members if not m.get("error")),
           **{key: v for key, v in ens.items() if key != "representative"}}
    (rep / "ensemble.json").write_text(json.dumps(doc))


def test_combine_medians_and_representative(tmp_path):
    ds = _members(tmp_path, [0.90, 0.95, 0.92], [70.0, 74.0, 71.0], [2.0, 3.0, 2.4])
    ens = combine(ds)
    assert ens["girths_m"]["waist"] == {"median": 0.92, "min": 0.9, "max": 0.95, "range": 0.05, "n": 3}
    assert "hip" not in ens["girths_m"]  # no value in any member
    assert ens["volumes_l"]["total"]["median"] == 71.0 and ens["volumes_l"]["trunk"]["median"] == 35.5
    assert ens["posture"]["head_forward_cm"]["value"]["median"] == 2.4
    assert ens["representative"] == str(ds[2])  # the member at the medians


def test_reported_measurements_use_medians_and_flag_spread(tmp_path):
    ds = _members(tmp_path, [0.90, 0.95, 0.92], [70.0, 74.0, 71.0], [2.0, 3.0, 2.4])
    ens = combine(ds)
    rep = ds[2]
    assert reported_measurements(ds[0])["girths"]["waist"]["value_m"] == 0.90  # no ensemble.json: unchanged
    _write_ensemble(rep, ens, 4, [{"bin_phase": 0}, {"bin_phase": 0.25}, {"bin_phase": 0.5},
                                  {"bin_phase": 0.75, "error": "stage 5 status fail (loop_closure)"}])
    m = reported_measurements(rep)
    w = m["girths"]["waist"]
    assert w["value_m"] == 0.92 and w["processing_spread"]["range"] == 0.05
    assert w["reliability"] == "not reliable"  # 5 cm > 2 cm limit
    assert any("processing spread 5.0 cm" in f for f in w["flags"])
    assert m["volumes"]["total_l"] == 71.0 and any("processing spread 4.00 L" in f for f in m["volumes"]["flags"])
    assert m["posture"]["indicators"]["head_forward_cm"]["value"] == 2.4  # range 1.0 cm < 1.5 cm: no flag
    assert m["ensemble"]["succeeded"] == 3 and len(m["ensemble"]["failed"]) == 1


def test_small_spread_keeps_reliability(tmp_path):
    ds = _members(tmp_path, [0.920, 0.925, 0.930], [71.0, 71.5, 72.0], [2.0, 2.1, 2.2])
    for d in ds:  # members with no flags of their own
        m = json.loads((d / "measurements.json").read_text())
        m["girths"]["waist"].update(reliability="ok", flags=[])
        (d / "measurements.json").write_text(json.dumps(m))
    ens = combine(ds)
    rep = ds[1]
    _write_ensemble(rep, ens, 3, [{"bin_phase": j / 3} for j in range(3)])
    w = reported_measurements(rep)["girths"]["waist"]
    assert w["value_m"] == 0.925 and w["reliability"] == "ok" and w["flags"] == []
    assert SPREAD_LIMITS["girth_cm"] == 2.0


def test_report_shows_median_and_range(tmp_path):
    pytest.importorskip("cv2")
    from digitaltrack.bodyscan.report import write_report
    ds = _members(tmp_path, [0.90, 0.95, 0.92], [70.0, 74.0, 71.0], [2.0, 3.0, 2.4])
    ens = combine(ds)
    _write_ensemble(ds[2], ens, 3, [{"bin_phase": j / 3} for j in range(3)])
    out = write_report(ds[2])
    rec = json.loads((out / "report.json").read_text())
    assert rec["scan"]["girths"]["waist"]["value_cm"] == 92.0
    assert rec["scan"]["girths"]["waist"]["processing_range_cm"] == 5.0
    assert rec["scan"]["processing"]["note"] == "median of 3 keyframe sets"
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "92.0 cm <small>(range 5.0)</small>" in html and "median of 3 keyframe sets" in html

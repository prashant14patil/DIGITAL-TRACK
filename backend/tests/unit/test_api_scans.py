"""Web API for body-scan jobs and results (digitaltrack.api.scans), with a stand-in pipeline runner."""

from __future__ import annotations

import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("cv2")

from digitaltrack.api.app import create_app  # noqa: E402
from support.fakefit import fake_fit  # noqa: E402

RUN, FIT = "run_20261208T100000Z", "fit_20261208T100500Z"


def _stray_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("rec01/odometry.csv", "timestamp, frame, x, y, z\n0, 000000, 0, 0, 0\n")
        z.writestr("rec01/depth/000000.png", b"x")
    return buf.getvalue()


@pytest.fixture()
def app(tmp_path):
    calls = []

    def runner(recording, out_dir, subject_id, progress):  # same contract as default_runner
        progress("fake stages 2-8")
        calls.append((recording.name, out_dir.name, subject_id))
        return fake_fit(out_dir, RUN, FIT)

    c = TestClient(create_app(tmp_path / "data" / "uploads", serve_frontend=False, results_dir=tmp_path / "results",
                              scan_runner=runner, scans_inline=True))
    return c, calls, tmp_path


def _upload(c, payload: bytes, **meta) -> str:
    uid = c.post("/api/uploads", json={"label": "scan", "contains_person": True, "consent_confirmed": True,
                                       "subject_id": "P01", **meta}).json()["id"]
    assert c.put(f"/api/uploads/{uid}/files", params={"path": "scan.zip"}, content=payload).status_code == 200
    assert c.post(f"/api/uploads/{uid}/finalize", json={"files": [{"path": "scan.zip", "size": len(payload)}]}).status_code == 200
    return uid


def test_scan_job_to_results_and_report(app):
    c, calls, tmp = app
    uid = _upload(c, _stray_zip())
    j = c.post("/api/scans", json={"upload_id": uid, "subject_id": "P01"}).json()
    assert j["status"] == "done", j
    assert calls == [("rec01", "rec01", "P01")]
    sid = j["scan_id"]
    assert sid == f"rec01~{RUN}~{FIT}"
    lst = c.get("/api/scans").json()
    assert [s["id"] for s in lst] == [sid] and lst[0]["girths_cm"]["waist"] == 91.8
    d = c.get(f"/api/scans/{sid}").json()
    assert d["measurements"]["volumes"]["total_l"] == 69.6 and d["reports"] == []
    assert c.get(f"/api/scans/{sid}/avatar.ply").status_code == 200
    rid = c.post("/api/readings", json={"date": "2026-12-08", "weight_kg": 70, "body_fat_pct": 20,
                                        "muscle_kg": 52}).json()["id"]
    r = c.post(f"/api/scans/{sid}/report", json={"reading_id": rid, "scan_date": "2026-12-08", "subject_id": "P01"})
    assert r.status_code == 201, r.text
    rep = r.json()
    assert rep["data"]["bcm"]["reading"]["weight_kg"] == 70 and rep["data"]["pairing"]["same_session"]
    h = c.get(rep["url"])
    assert h.status_code == 200 and "Body composition (Tanita BCM)" in h.text
    assert c.get(f"/api/scans/{sid}").json()["latest_report"]["subject_id"] == "P01"


def test_bad_ids_and_failures(app):
    c, _, tmp = app
    assert c.get("/api/scans/..~..~x").status_code == 404
    assert c.get(f"/api/scans/rec01~{RUN}~{FIT}").status_code == 404  # nothing made yet
    assert c.post("/api/scans", json={"upload_id": "nope"}).status_code == 404
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("notes.txt", "no recording here")
    j = c.post("/api/scans", json={"upload_id": _upload(c, buf.getvalue())}).json()
    assert j["status"] == "failed" and "found 0" in j["error"]
    assert c.get(f"/api/scans/jobs/{j['id']}").json()["status"] == "failed"
    assert c.get("/api/scans/jobs/j_zzz").status_code == 404


def test_permanent_delete_removes_results(app):
    c, _, tmp = app
    uid = _upload(c, _stray_zip())
    c.post("/api/scans", json={"upload_id": uid})
    assert (tmp / "results" / "rec01").is_dir()
    assert c.delete(f"/api/uploads/{uid}", params={"permanently": True}).status_code == 204
    assert not (tmp / "results" / "rec01").exists()
    assert c.get("/api/scans").json() == []


def test_results_name_is_safe():
    from pathlib import Path

    from digitaltrack.api.scans import _ID, results_name
    assert results_name(Path("x/ba10116ca4")) == "ba10116ca4"
    n = results_name(Path("x/my scan (2)"))
    assert n == "my_scan__2_" and _ID.fullmatch(f"{n}~{RUN}~{FIT}")


def test_ensemble_members_are_hidden_and_medians_shown(app):
    c, _, tmp = app
    from digitaltrack.bodyscan.ensemble import combine
    root = tmp / "results" / "rec02"
    ds = []
    for i, w in enumerate([0.90, 0.93, 0.91]):
        d = fake_fit(root, f"run_2026120{i}T100000Z", FIT)
        m = json.loads((d / "measurements.json").read_text())
        m["girths"]["waist"]["value_m"] = w
        (d / "measurements.json").write_text(json.dumps(m))
        ds.append(d)
    ens = combine(ds)
    rep = ds[2]
    (rep / "ensemble.json").write_text(json.dumps({"version": "t", "k": 3, "succeeded": 3,
                                                    "members": [{"bin_phase": j / 3} for j in range(3)],
                                                    **{k: v for k, v in ens.items() if k != "representative"}}))
    for d in ds[:2]:
        (d / "ensemble_member.json").write_text("{}")
    lst = c.get("/api/scans").json()
    assert [s["id"] for s in lst] == [f"rec02~run_20261202T100000Z~{FIT}"]
    assert lst[0]["girths_cm"]["waist"] == 91.0 and lst[0]["processing"] == "median of 3 keyframe sets"
    d = c.get(f"/api/scans/{lst[0]['id']}").json()
    assert d["measurements"]["girths"]["waist"]["processing_spread"]["range"] == 0.03

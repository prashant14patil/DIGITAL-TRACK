import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from digitaltrack.api.readings import ReadingStore, make_readings_router
from digitaltrack.api.readings_import import parse_readings_csv

CSV = (
    "Date,Weight (kg),Body Fat (%),Muscle Mass (kg),Right Arm Fat (%),Left Arm Fat (%),Trunk Fat (%),"
    "Right Leg Fat (%),Left Leg Fat (%)\n"
    "2026-03-12,72.4,24.1,52.0,20.1,20.3,25.0,22.0,22.2\n"
    "25/08/2026,70.0,21.0,53.5,18.0,18.2,22.0,20.0,20.1\n"
    "bad,70,20,50,1,1,1,1,1\n"
)


def test_parse_matches_columns_by_name_and_reports_bad_rows():
    out = parse_readings_csv(CSV)
    assert [r["date"] for r in out["readings"]] == ["2026-03-12", "2026-08-25"]
    assert out["readings"][0]["segments"]["left_arm"]["fat_pct"] == 20.3
    assert out["segments_found"] and len(out["skipped"]) == 1 and "date" in out["skipped"][0]["reason"]


def test_semicolon_and_decimal_comma_without_segments():
    out = parse_readings_csv("Date;Weight;Fat;Muscle mass\n2026-01-02;70,5;20,0;50,0\n")
    r = out["readings"][0]
    assert r["weight_kg"] == 70.5 and r["segments"] is None and not out["segments_found"]


def test_missing_header_is_refused():
    with pytest.raises(ValueError):
        parse_readings_csv("a,b\n1,2\n")


def test_endpoint_dedupes(tmp_path):
    app = FastAPI()
    app.include_router(make_readings_router(ReadingStore(tmp_path / "r.json")))
    c = TestClient(app)
    first = c.post("/api/readings/import", json={"text": CSV}).json()
    again = c.post("/api/readings/import", json={"text": CSV}).json()
    assert first["added"] == 2 and again["added"] == 0 and again["duplicates"] == 2
    assert len(c.get("/api/readings").json()["readings"]) == 2
    assert c.post("/api/readings/import", json={"text": "x"}).status_code == 422

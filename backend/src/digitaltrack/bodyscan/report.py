"""Stage 8: one report joining a body scan (stages 2-7) with a Tanita BCM reading (plan: "Combine with Tanita BCM").

Rules (CLAUDE.md "Claims and health wording"):
  * Body composition comes ONLY from the BCM reading, shown exactly as imported; nothing is computed from it and
    nothing about composition is derived from the scan geometry.
  * Scan values are geometry (girths of the fitted body) with their own reliability flags and the published
    iPad-LiDAR limits of agreement (about +/-3 cm); no better accuracy is claimed.
  * No health categories, ranges or diagnoses are added.

BCM input: the real Tanita export format is still unknown, so a reading comes from the tolerant name-matched CSV
importer (digitaltrack.api.readings_import) or from a JSON file holding one Reading record. The file's SHA-256 is
logged so the report can be traced to it.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
from datetime import date as _date
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPORT_VERSION = "bodyscan-report-0.1"
LIDAR_LOA_CM = 3.0  # published iPad LiDAR limits of agreement on living people (stack research); not our own result
CLAIMS = [
    "Body composition (weight, body fat, muscle, segmental fat) is measured by the Tanita BCM only and shown as "
    "exported. The 3D scan does not measure fat, muscle or any internal composition.",
    f"Girths come from a body model fitted to an iPad LiDAR scan. Published iPad LiDAR studies on living people show "
    f"limits of agreement of about +/-{LIDAR_LOA_CM:.0f} cm; this system has not yet been validated against tape "
    "measurements, so no better accuracy is claimed.",
    "This report is wellness information, not a medical diagnosis.",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bcm(path: str | Path, reading_date: str | None = None) -> dict:
    """One BCM reading + where it came from. CSV/TSV via the tolerant importer; .json = one Reading record.

    With several readings in a CSV, reading_date (YYYY-MM-DD) must pick exactly one; it is never guessed."""
    from ..api.readings import Reading
    from ..api.readings_import import IMPORT_VERSION, parse_readings_csv

    path = Path(path)
    src = {"file": path.name, "sha256": _sha256(path)}
    if path.suffix.lower() == ".json":
        r = Reading(**json.loads(path.read_text(encoding="utf-8"))).model_dump()
        if reading_date and r["date"] != reading_date:
            raise ValueError(f"the reading in {path.name} is dated {r['date']}, not {reading_date}")
        return {"reading": r, "source": {**src, "format": "reading-json"}, "skipped_rows": []}
    parsed = parse_readings_csv(path.read_text(encoding="utf-8-sig", errors="replace"))
    rows = parsed["readings"]
    if reading_date:
        rows = [r for r in rows if r["date"] == reading_date]
    if not rows:
        raise ValueError(f"no readable BCM reading{' dated ' + reading_date if reading_date else ''} in {path.name}"
                         f" (skipped rows: {parsed['skipped'][:5]})")
    if len(rows) > 1:
        dates = sorted({r["date"] for r in rows})
        raise ValueError(f"{len(rows)} readings in {path.name} ({', '.join(dates[:8])}"
                         f"{'...' if len(dates) > 8 else ''}); choose one with --bcm-date"
                         + (" (several on that date: split the file)" if reading_date else ""))
    return {"reading": rows[0], "source": {**src, "format": "csv", "import_version": IMPORT_VERSION,
                                          "columns": parsed["columns"]}, "skipped_rows": parsed["skipped"]}


def _views_png(vertices: np.ndarray, faces: np.ndarray, bones: dict, heights: dict[str, float], px: int = 360) -> str:
    """Front and side silhouettes of the fitted body (orthographic, filled triangles) with the girth planes; PNG as
    base64. The front is the model's own face direction (eyes - neck), so a heading flag also applies here."""
    import cv2

    eyes = (np.asarray(bones["eye.L"]) + np.asarray(bones["eye.R"])) / 2
    fwd = (eyes - np.asarray(bones["neck01"]))[:2]
    fwd = fwd / np.linalg.norm(fwd)
    right = np.array([fwd[1], -fwd[0]])
    xy = vertices[:, :2] - vertices[:, :2].mean(0)
    z = vertices[:, 2]
    z0, z1 = float(z.min()), float(z.max())
    s = (px - 20) / (z1 - z0)
    w = int(px * 0.6)
    panels = []
    for horiz, shade in ((xy @ right, 170), (xy @ fwd, 150)):
        img = np.full((px, w, 3), 255, np.uint8)
        u = (horiz * s + w / 2).astype(np.int32)
        v = ((z1 - z) * s + 10).astype(np.int32)
        uv = np.stack([u, v], 1)
        cv2.fillPoly(img, list(uv[faces]), (shade, shade, shade), lineType=cv2.LINE_AA)
        for name, h in heights.items():
            if h is None:
                continue
            y = int((z1 - h) * s + 10)
            cv2.line(img, (0, y), (w - 1, y), (40, 90, 200), 1, cv2.LINE_AA)
            cv2.putText(img, name, (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 90, 200), 1, cv2.LINE_AA)
        panels.append(img)
    ok, buf = cv2.imencode(".png", np.hstack([panels[0], np.full((px, 6, 3), 255, np.uint8), panels[1]]))
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _volumes(m: dict) -> dict | None:
    v = m.get("volumes")
    if not v:
        return None
    return {"parts_l": {k: x["value_l"] for k, x in v["parts"].items()}, "total_l": v["total_l"],
            "reliability": v.get("reliability", "not assessed"), "flags": v.get("flags", []),
            "notes": v["notes"], "definitions": v["definitions"]}


def _posture(m: dict) -> dict | None:
    p = m.get("posture")
    if not p:
        return None
    return {"indicators": p["indicators"], "not_measured": p["not_measured"], "notes": p["notes"],
            "reliability": p.get("reliability", "not assessed"), "flags": p.get("flags", []),
            "definitions": p["definitions"]}


def _pose(m: dict) -> dict:
    pc = m.get("pose_check")
    if not pc:
        return {"status": "not checked", "note": "measured before the A-pose check existed"}
    return {"status": pc["status"], "measured": pc["measured"], "limits": pc["limits"],
            "limits_status": pc["limits_status"], "advice": pc["advice"], "affects": sorted(pc["effects"])}


def build_report(fit_dir: str | Path, bcm: dict | None, subject_id: str | None = None,
                 scan_date: str | None = None) -> dict:
    """Report dict from a fit folder (measurements.json, fit_state.npz) and an optional load_bcm() result."""
    from .ensemble import reported_measurements
    fit_dir = Path(fit_dir)
    m = reported_measurements(fit_dir)  # ensemble medians when the scan was processed K times
    run_log = json.loads((fit_dir.parent / "run_log.json").read_text(encoding="utf-8"))
    girths = {}
    for name, g in m["girths"].items():
        v = g.get("value_m")
        girths[name] = {"value_cm": None if v is None else round(v * 100, 1),
                        "height_above_floor_cm": None if g.get("height_m") is None else round(g["height_m"] * 100, 1),
                        "reliability": g.get("reliability", "not assessed"), "flags": g.get("flags", []),
                        "processing_range_cm": None if not g.get("processing_spread")
                        else round(g["processing_spread"]["range"] * 100, 1)}
    rec = {"report_version": REPORT_VERSION, "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
           "subject_id": subject_id, "claims": CLAIMS,
           "scan": {"fit_folder": str(fit_dir), "recording": Path(run_log["input"]["recording"]).name,
                    "recording_sha256": run_log["input"]["sha256"], "scan_date": scan_date,
                    "stage5_status": run_log["status"], "girth_definitions": m["definitions"],
                    "scale_validated": m["scale_validated"], "girths": girths,
                    "fitted_body_height_cm": round(m["height_of_fitted_body_m"] * 100, 1),
                    "fitted_body_height_note": "height of the fitted model, not a stadiometer height",
                    "lidar_limits_of_agreement_cm": LIDAR_LOA_CM,
                    "volumes": _volumes(m), "posture": _posture(m), "pose_check": _pose(m),
                    "processing": m.get("ensemble") or {"note": "single processing run; processing spread unknown"}},
           "bcm": None, "pairing": None}
    if bcm is not None:
        rec["bcm"] = {"reading": bcm["reading"], "source": bcm["source"], "skipped_rows": len(bcm["skipped_rows"]),
                      "note": "values exactly as exported by the BCM; nothing computed"}
        if scan_date:
            gap = abs((_date.fromisoformat(bcm["reading"]["date"]) - _date.fromisoformat(scan_date)).days)
            rec["pairing"] = {"days_between_scan_and_bcm": gap,
                              "same_session": gap == 0,
                              "warning": None if gap == 0 else f"BCM reading is {gap} day(s) from the scan"}
        else:
            rec["pairing"] = {"days_between_scan_and_bcm": None, "same_session": None,
                              "warning": "scan date not given (--scan-date): pairing with the BCM reading unchecked"}
    return rec


def _rel_html(x: dict) -> str:
    e = html.escape
    cls = "ok" if x["reliability"] == "ok" else "bad"
    fl = "".join(f"<li>{e(f)}</li>" for f in x["flags"])
    return f"<p>Reliability: <span class='rel {cls}'>{e(x['reliability'])}</span></p><ul>{fl}</ul>"


def _html(rec: dict, png_b64: str) -> str:
    e = html.escape
    sc = rec["scan"]
    rows = []
    for name, g in sc["girths"].items():
        val = "-" if g["value_cm"] is None else f"{g['value_cm']:.1f} cm"
        if g.get("processing_range_cm") is not None:
            val += f" <small>(range {g['processing_range_cm']:.1f})</small>"
        rel = g["reliability"]
        flags = "".join(f"<li>{e(f)}</li>" for f in g["flags"])
        rows.append(f"<tr><td>{e(name.capitalize())}</td><td class=num>{val}</td>"
                    f"<td class='rel {'ok' if rel == 'ok' else 'bad'}'>{e(rel)}</td><td><ul>{flags}</ul></td></tr>")
    bcm_html = "<p class=muted>No BCM reading attached (--bcm).</p>"
    if rec["bcm"]:
        r = rec["bcm"]["reading"]
        items = [("Date", r["date"]), ("Weight", f"{r['weight_kg']} kg"), ("Body fat", f"{r['body_fat_pct']} %"),
                 ("Muscle mass", f"{r['muscle_kg']} kg")]
        seg = ""
        if r.get("segments"):
            seg = ("<h3>Segmental body fat</h3><table><tr><th>Segment</th><th>Fat</th></tr>" + "".join(
                f"<tr><td>{e(k.replace('_', ' '))}</td><td class=num>{v['fat_pct']} %</td></tr>"
                for k, v in r["segments"].items()) + "</table>")
        src = rec["bcm"]["source"]
        pair = rec["pairing"] or {}
        warn = f"<p class=warn>{e(pair['warning'])}</p>" if pair.get("warning") else ""
        bcm_html = ("<table>" + "".join(f"<tr><td>{e(k)}</td><td class=num>{e(str(v))}</td></tr>" for k, v in items)
                    + f"</table>{seg}{warn}<p class=muted>Source: {e(src['file'])} (sha256 {e(src['sha256'][:12])}…), "
                    f"{e(rec['bcm']['note'])}.</p>")
    extra = ""
    if sc.get("volumes"):
        v = sc["volumes"]
        extra += ("<h2>Segment volumes (scan geometry)</h2><table><tr><th>Part</th><th class=num>Volume</th></tr>"
                  + "".join(f"<tr><td>{e(k.replace('_', ' '))}</td><td class=num>{x:.2f} L</td></tr>"
                            for k, x in v["parts_l"].items())
                  + f"<tr><td><b>Whole body</b></td><td class=num><b>{v['total_l']:.2f} L</b></td></tr></table>"
                  + _rel_html(v) + "<ul>" + "".join(f"<li>{e(n)}</li>" for n in v["notes"]) + "</ul>")
    if sc.get("posture"):
        p = sc["posture"]
        unit = {"cm": "cm", "deg": "°"}
        def _chg(x, u):
            return "–" if x.get("change_from_rest") is None else f"{x['change_from_rest']:+.1f} {u}"
        prow = "".join(f"<tr><td>{e(k.rsplit('_', 1)[0].replace('_', ' ').capitalize())}</td>"
                       f"<td class=num>{x['value']:+.1f} {unit[k.rsplit('_', 1)[1]]}</td>"
                       f"<td class=num>{_chg(x, unit[k.rsplit('_', 1)[1]])}</td><td>{e(x['sign'])}</td></tr>"
                       for k, x in p["indicators"].items())
        nm = "".join(f"<li>{e(k)}: {e(r)}</li>" for k, r in p["not_measured"].items())
        extra += ("<h2>Posture indicators (wellness screening, not a diagnosis)</h2><table><tr><th>Indicator</th>"
                  f"<th class=num>Value</th><th class=num>Change from model rest</th><th>Sign</th></tr>{prow}</table>" + _rel_html(p)
                  + "<ul>" + "".join(f"<li>{e(n)}</li>" for n in p["notes"]) + "</ul>"
                  + f"<h3>Not measured</h3><ul>{nm}</ul>")
    pc = sc.get("pose_check") or {"status": "not checked"}
    pm = pc.get("measured", {})
    if pc["status"] == "ok":
        pose_html = "<p><span class='rel ok'>A-pose ok</span>: the person stood within the capture A-pose.</p>"
    elif pc["status"] == "not checked":
        pose_html = "<p class=muted>A-pose not checked for this scan.</p>"
    else:
        pose_html = ("<p><span class='rel bad'>Not in A-pose</span>: affected measurements ("
                     + e(", ".join(pc["affects"])) + ") are marked not reliable; a new scan in A-pose is advised.</p><ul>"
                     + "".join(f"<li>{e(a)}</li>" for a in pc["advice"]) + "</ul>")
    if pm:
        pose_html += (f"<p class=muted>Arms {pm['arm_angle_left_deg']}° (left) / {pm['arm_angle_right_deg']}° (right) "
                      f"out from the body, feet {pm['feet_apart_cm']} cm apart; targets "
                      f"{pc['limits']['arm_angle_min_deg']:.0f}-{pc['limits']['arm_angle_max_deg']:.0f}° and "
                      f"{pc['limits']['feet_apart_min_cm']:.0f}-{pc['limits']['feet_apart_max_cm']:.0f} cm "
                      f"({e(pc['limits_status'])}).</p>")
    img = f"<img alt='fitted body, front and side' src='data:image/png;base64,{png_b64}'>" if png_b64 else ""
    claims = "".join(f"<li>{e(c)}</li>" for c in rec["claims"])
    subj = e(rec["subject_id"] or "-")
    return f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><title>Body scan report {subj}</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;color:#1d1d1f;max-width:980px;margin:24px auto;padding:0 16px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:17px;margin:22px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}}
h3{{font-size:14px;margin:14px 0 6px}} .muted{{color:#666;font-size:12px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:24px}} table{{border-collapse:collapse;width:100%}}
td,th{{text-align:left;padding:5px 8px;border-bottom:1px solid #eee;vertical-align:top}} .num{{text-align:right;
font-variant-numeric:tabular-nums;white-space:nowrap}} ul{{margin:0;padding-left:16px;font-size:12px;color:#555}}
.rel.ok{{color:#1a7f37}} .rel.bad{{color:#b35900}} .warn{{color:#b35900}} img{{max-width:100%;border:1px solid #eee}}
@media (max-width:760px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>Body scan report</h1>
<p class=muted>Subject {subj} · scan date {e(sc['scan_date'] or 'not given')} · recording {e(sc['recording'])} ·
{e(rec['report_version'])} · created {e(rec['created_utc'])}</p>
<div class=grid>
<section><h2>Body composition (Tanita BCM)</h2>{bcm_html}</section>
<section><h2>3D scan: fitted body</h2>{img}
<p class=muted>Front and side views of the body model fitted to the scan; lines mark the girth heights.
Fitted model height {sc['fitted_body_height_cm']} cm ({e(sc['fitted_body_height_note'])}).</p></section>
</div>
<h2>Capture pose (A-pose check)</h2>{pose_html}
<h2>Girths (scan geometry)</h2>
<table><tr><th>Girth</th><th class=num>Value</th><th>Reliability</th><th>Flags</th></tr>{''.join(rows)}</table>
<p class=muted>Definitions {e(sc['girth_definitions'])}; scale validated: {'yes' if sc['scale_validated'] else 'no'}.
Processing: {e(sc['processing']['note'])}{'' if not sc['processing'].get('failed') else f" ({len(sc['processing']['failed'])} failed)"}.
A range is how much the value moved between keyframe sets of this one recording, before any capture-to-capture
difference.</p>
{extra}
<h2>About these numbers</h2><ul>{claims}</ul>
</body></html>
"""


def write_report(fit_dir: str | Path, bcm_path: str | Path | None = None, bcm_date: str | None = None,
                 subject_id: str | None = None, scan_date: str | None = None, out: str | Path | None = None) -> Path:
    """Writes report.json + report.html into out (default <fit_dir>/report_<UTC>); returns that folder."""
    fit_dir = Path(fit_dir)
    if scan_date:
        _date.fromisoformat(scan_date)
    bcm = load_bcm(bcm_path, bcm_date) if bcm_path else None
    rec = build_report(fit_dir, bcm, subject_id=subject_id, scan_date=scan_date)
    st = np.load(fit_dir / "fit_state.npz")
    bones = {str(n): h for n, h in zip(st["bone_names"], st["bone_heads"])}
    m = json.loads((fit_dir / "measurements.json").read_text(encoding="utf-8"))  # shown body's own slice heights
    heights = {k: g.get("height_m") for k, g in m["girths"].items()}
    png = _views_png(st["vertices"].astype(np.float64), st["faces"], bones, heights)
    out = Path(out) if out else fit_dir / f"report_{rec['created_utc']}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    (out / "report.html").write_text(_html(rec, png), encoding="utf-8")
    return out

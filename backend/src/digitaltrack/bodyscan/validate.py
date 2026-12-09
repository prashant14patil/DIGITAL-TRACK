"""Tape-measure validation of the body scan (plan next step: "compare scan girths with tape measurements").

Input: a CSV filled in at the capture session, one row per scan (several scans per subject = repeat scans):

  subject,scan,fit_dir,waist_1,waist_2,hip_1,hip_2,chest_1,chest_2,height_mm
  P01,P01-s1,results/bodyscan/<rec>/run_<UTC>/fit_<UTC>,812,815,1003,1001,948,950,1712

Tape values in mm (any number of `<girth>_<k>` columns; their mean is the reference), height from a stadiometer in
mm (optional; it is the simplest scale check). Empty cells are allowed.

Output (<out>/): validation_rows.json, validation_summary.json, validation_report.md.
  accuracy       per girth and fitted height vs stadiometer: bias, SD, Bland-Altman limits, MAE (the legacy
                 digitaltrack.validation.stats, unchanged), on all scans and on scans whose girth was 'ok'
  repeatability  per girth, per segment volume and per posture indicator, from subjects with >= 2 scans:
                 within-subject SD, SDC95 (needs no tape)
Read-only on every fit folder. Numbers here are the only basis for an accuracy statement (CLAUDE.md).
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .ensemble import reported_measurements

VALIDATE_VERSION = "bodyscan-validate-0.1"
GIRTHS = ("waist", "hip", "chest")


def read_sheet(text: str) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    out = []
    for k, r in enumerate(rows, start=2):
        r = {(h or "").strip().lower(): (v or "").strip() for h, v in r.items()}
        if not any(r.values()):
            continue
        for need in ("subject", "scan", "fit_dir"):
            if not r.get(need):
                raise ValueError(f"row {k}: '{need}' is empty")
        tape = {}
        for g in GIRTHS:
            vals = [float(v) for h, v in r.items() if re.fullmatch(rf"{g}_\d+", h) and v]
            if vals:
                tape[g] = vals
        h = r.get("height_mm")
        out.append({"subject": r["subject"], "scan": r["scan"], "fit_dir": r["fit_dir"], "tape_mm": tape,
                    "height_mm": float(h) if h else None})
    if not out:
        raise ValueError("the sheet has no rows")
    return out


def _repeatability(values: dict[str, list[float]]) -> dict | None:
    rep = [np.array(v, float) for v in values.values() if len(v) >= 2]
    if not rep:
        return None
    sw = float(np.sqrt(np.mean([g.var(ddof=1) for g in rep])))
    return {"repeat_subjects": len(rep), "within_subject_sd": round(sw, 3), "sdc95": round(1.96 * np.sqrt(2) * sw, 3),
            "mean": round(float(np.mean(np.concatenate(rep))), 3)}


def run_validation(sheet: list[dict], out_dir: str | Path, base: str | Path = ".", title: str = "Body scan validation",
                   conditions: str = "conditions not recorded") -> dict:
    from ..validation.stats import markdown, summarise

    base, out = Path(base), Path(out_dir)
    rows, excluded = [], []
    rep: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for s in sheet:
        fd = Path(s["fit_dir"])
        fd = fd if fd.is_absolute() else base / fd
        mf = fd / "measurements.json"
        if not mf.is_file():
            excluded.append({"scan": s["scan"], "reason": f"no measurements.json in {fd}"})
            continue
        m = reported_measurements(fd)  # ensemble medians when the scan was processed K times
        for g in GIRTHS:
            gm = m["girths"].get(g, {})
            v = gm.get("value_m")
            tape = s["tape_mm"].get(g)
            rows.append({"subject": s["subject"], "scan": s["scan"], "measurement": g,
                         "mesh_mm": None if v is None else round(v * 1000, 1),
                         "ref_mm": None if not tape else round(float(np.mean(tape)), 1),
                         "tape_spread_mm": None if not tape else round(max(tape) - min(tape), 1),
                         "status": gm.get("reliability", "not assessed"), "flags": gm.get("flags", [])})
            if v is not None:
                rep[f"girth {g} (mm)"][s["subject"]].append(v * 1000)
        hf = m.get("height_of_fitted_body_m")
        rows.append({"subject": s["subject"], "scan": s["scan"], "measurement": "height (fitted vs stadiometer)",
                     "mesh_mm": None if hf is None else round(hf * 1000, 1), "ref_mm": s["height_mm"],
                     "status": "scale check", "flags": []})
        for part, x in (m.get("volumes") or {}).get("parts", {}).items():
            rep[f"volume {part} (L)"][s["subject"]].append(x["value_l"])
        if m.get("volumes"):
            rep["volume total (L)"][s["subject"]].append(m["volumes"]["total_l"])
        for name, x in (m.get("posture") or {}).get("indicators", {}).items():
            rep[f"posture {name}"][s["subject"]].append(x["value"])
    all_s = summarise(rows)
    ok_s = summarise([r for r in rows if r["status"] in ("ok", "scale check")])
    repeat = {k: _repeatability(v) for k, v in sorted(rep.items())}
    summary = {"validate_version": VALIDATE_VERSION, "n_scans": len(sheet), "excluded_scans": excluded,
               "accuracy_all_scans": all_s, "accuracy_reliable_only": ok_s, "repeatability_no_tape": repeat,
               "lidar_published_loa_mm": 30.0,
               "note": "accuracy may be quoted only from these numbers (with n and conditions), never better than "
                       "they show"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation_rows.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (out / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = markdown(all_s, title=title + ": all scans", conditions=conditions)
    md += "\n" + markdown(ok_s, title="Only girths flagged 'ok' (plus height)", conditions="same scans").replace(
        "# ", "## ", 1)
    md += "\n## Repeatability without tape (subjects with >= 2 scans)\n\n| quantity | subjects | mean | Sw | SDC95 |\n" \
          "|---|---|---|---|---|\n"
    for k, r in repeat.items():
        md += (f"| {k} | – | – | – | – |\n" if r is None else
               f"| {k} | {r['repeat_subjects']} | {r['mean']} | {r['within_subject_sd']} | {r['sdc95']} |\n")
    if excluded:
        md += "\nExcluded scans:\n" + "".join(f"- {e['scan']}: {e['reason']}\n" for e in excluded)
    (out / "validation_report.md").write_text(md, encoding="utf-8")
    return summary

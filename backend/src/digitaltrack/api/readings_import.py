"""Tolerant CSV/TSV import of body-composition readings (Tanita-style exports).

The real Tanita export layout is not known yet, so columns are matched by NAME (case/punctuation-insensitive,
common synonyms), never by position. Rows that cannot be read are reported with the reason, never guessed.
Values are stored exactly as in the file; nothing is computed. Dates: YYYY-MM-DD, YYYY/MM/DD or DD/MM/YYYY
(day first; month-first files are not assumed)."""

from __future__ import annotations

import csv
import io
import re
from datetime import date as _date

from pydantic import ValidationError

from .readings import SEGMENTS, Reading

IMPORT_VERSION = "readings-import-0.1"

_ALIASES = {
    "date": ("date", "measurement date", "measured on", "date time", "datetime", "timestamp"),
    "weight_kg": ("weight kg", "weight", "body weight", "weight kg "),
    "body_fat_pct": ("body fat", "body fat pct", "fat", "fat pct", "bodyfat", "bf pct", "body fat percentage"),
    "muscle_kg": ("muscle mass", "muscle mass kg", "muscle kg", "muscle", "muscle weight"),
}
for _s in SEGMENTS:
    _w = _s.replace("_", " ")
    _a = _s.split("_")
    _flip = f"{_a[-1]} {_a[0]}" if len(_a) == 2 else _w
    _ALIASES[_s] = tuple({f"{_w} fat", f"{_w} fat pct", f"{_w} pct", f"{_w} body fat", f"fat {_w}", f"{_w} fat percentage",
                          f"{_flip} fat", f"{_flip} fat pct"})


def _norm(h: str) -> str:
    h = h.lower().replace("%", " pct ").replace("(", " ").replace(")", " ").replace("_", " ")
    return re.sub(r"[^a-z0-9]+", " ", h).strip()


def _number(v: str) -> float | None:
    v = v.strip().replace(",", ".") if v and v.count(",") == 1 and "." not in v else (v or "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?", v)
    return float(m.group()) if m else None


def _date_of(v: str) -> str | None:
    v = v.strip()[:10]
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", v)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", v)
        if not m:
            return None
        d, mo, y = map(int, m.groups())
    try:
        return _date(y, mo, d).isoformat()
    except ValueError:
        return None


def parse_readings_csv(text: str) -> dict:
    """-> {"readings": [Reading dicts], "skipped": [{"row", "reason"}], "columns": {field: header}, ...}."""
    text = text.lstrip("﻿")
    if not text.strip():
        raise ValueError("the file is empty")
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    rows = [r for r in rows if any(c.strip() for c in r)]
    # the header is the first row that names a date and a weight column
    head_i, cols = None, {}
    for i, r in enumerate(rows[:10]):
        found = {}
        for j, h in enumerate(r):
            n = _norm(h)
            for field, names in _ALIASES.items():
                if n in names and field not in found:
                    found[field] = j
        if "date" in found and "weight_kg" in found:
            head_i, cols = i, found
            break
    if head_i is None:
        raise ValueError("no header row with a date column and a weight column was found "
                         "(expected names like 'Date', 'Weight (kg)', 'Body fat (%)', 'Muscle mass (kg)')")
    out, skipped = [], []
    seg_cols = {s: cols[s] for s in SEGMENTS if s in cols}
    use_seg = len(seg_cols) == len(SEGMENTS)
    for k, r in enumerate(rows[head_i + 1:], start=head_i + 2):
        def cell(f):
            j = cols.get(f)
            return r[j] if j is not None and j < len(r) else ""
        d = _date_of(cell("date"))
        if d is None:
            skipped.append({"row": k, "reason": f"unreadable date '{cell('date')}'"})
            continue
        rec = {"date": d, "weight_kg": _number(cell("weight_kg")), "body_fat_pct": _number(cell("body_fat_pct")),
               "muscle_kg": _number(cell("muscle_kg")), "note": "imported", "segments": None}
        missing = [f for f in ("weight_kg", "body_fat_pct", "muscle_kg") if rec[f] is None]
        if missing:
            skipped.append({"row": k, "reason": "missing " + ", ".join(missing)})
            continue
        if use_seg:
            vals = {s: _number(r[j]) if j < len(r) else None for s, j in seg_cols.items()}
            if all(v is not None for v in vals.values()):
                rec["segments"] = {s: {"fat_pct": v, "category": None} for s, v in vals.items()}
        try:
            out.append(Reading(**rec).model_dump())
        except ValidationError as e:
            skipped.append({"row": k, "reason": "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())})
    headers = rows[head_i]
    return {"import_version": IMPORT_VERSION, "readings": out, "skipped": skipped,
            "columns": {f: headers[j] for f, j in cols.items()},
            "segments_found": use_seg}

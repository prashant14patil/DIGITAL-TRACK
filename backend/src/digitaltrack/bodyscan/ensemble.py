"""Median of K processing runs (2026-12-08): one recording, K keyframe sets, reported as median plus spread.

Why: on one recording, equally valid keyframe sets (a 0.02 deg floor change was enough to change them) gave girth
SD 2-3 cm after fit 0.7. The person sways during the turn, so each set of moments gives a slightly different body
(docs/bodyscan_pipeline.md "Processing spread and fit 0.7"). One run's number hides that; the median of K runs is
steadier and the spread says how much the processing alone moves it.

Members differ only in KeyframeParams.bin_phase = j / K (angle bins shifted by a fraction of a bin), so the
ensemble is deterministic. Each member is a normal stage 2-7 run (run_<UTC>/fit_<UTC>), in parallel processes.

Output, in the representative member's fit folder (the member closest to the medians; its avatar is shown):
  ensemble.json  members, failures, per-measure median / min / max / range.
The other members' fit folders get ensemble_member.json (pointing to the representative), so lists can hide them.
`reported_measurements(fit_dir)` gives measurements.json with the medians in place of the member's own values;
every consumer (API, report, validation) reads numbers through it.
"""

from __future__ import annotations

import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import median

ENSEMBLE_VERSION = "bodyscan-ensemble-0.1"
# PROVISIONAL (2026-12-08): processing range (max - min over members) above which a value is flagged not reliable.
SPREAD_LIMITS = {"girth_cm": 2.0, "volume_l": 2.0, "height_cm": 1.5, "posture_deg": 3.0, "posture_cm": 1.5}
GIRTHS = ("waist", "hip", "chest")


def _read(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else None


def _member(recording: str, out_dir: str, phase: float, argv: list[str]) -> dict:
    """One member, in a worker process: stages 2-5 with bin_phase = phase, then the fit (stages 6-7)."""
    from .pipeline import RunParams, run_fit, run_stray
    p = RunParams()
    p.keyframes = dataclasses.replace(p.keyframes, bin_phase=phase)
    out = {"phase": phase}
    try:
        run = run_stray(recording, out_dir, params=p, argv=argv + [f"bin_phase={phase:g}"], progress=lambda m: None)
        out["run"] = str(run)
        log = _read(run / "run_log.json")
        if log["status"] not in ("pass", "warn"):
            failed = [c["name"] for c in log["stages"].get("5_fusion", {}).get("checks", []) if c["status"] == "fail"]
            out["error"] = f"stage 5 status {log['status']}" + (f" ({', '.join(failed)})" if failed else "") + \
                (f": {log['error']}" if log.get("error") else "")
            return out
        out["fit"] = str(run_fit(run, argv=argv + [f"bin_phase={phase:g}"], progress=lambda m: None))
    except Exception as e:  # noqa: BLE001  (reported per member, never hidden)
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def _stats(vals: list[float], nd: int = 4) -> dict:
    return {"median": round(median(vals), nd), "min": round(min(vals), nd), "max": round(max(vals), nd),
            "range": round(max(vals) - min(vals), nd), "n": len(vals)}


def combine(fit_dirs: list[Path]) -> dict:
    """Per-measure statistics over member fits (their measurements.json) and the representative member."""
    ms = [_read(Path(d) / "measurements.json") for d in fit_dirs]
    out: dict = {"girths_m": {}, "volumes_l": {}, "height_m": None, "posture": {}}
    for g in GIRTHS:
        v = [m["girths"][g]["value_m"] for m in ms if m["girths"].get(g, {}).get("value_m") is not None]
        if v:
            out["girths_m"][g] = _stats(v)
    vt = [m["volumes"]["total_l"] for m in ms if m.get("volumes")]
    if vt:
        out["volumes_l"]["total"] = _stats(vt, 2)
        for part in ms[0]["volumes"]["parts"]:
            pv = [m["volumes"]["parts"][part]["value_l"] for m in ms
                  if m.get("volumes") and m["volumes"]["parts"].get(part, {}).get("value_l") is not None]
            if pv:
                out["volumes_l"][part] = _stats(pv, 2)
    hv = [m["height_of_fitted_body_m"] for m in ms if m.get("height_of_fitted_body_m") is not None]
    if hv:
        out["height_m"] = _stats(hv)
    for k in (ms[0].get("posture") or {}).get("indicators", {}):
        for field in ("value", "change_from_rest"):
            v = [m["posture"]["indicators"][k][field] for m in ms
                 if m["posture"]["indicators"].get(k, {}).get(field) is not None]
            if v:
                out["posture"].setdefault(k, {})[field] = _stats(v, 1)

    def dist(m: dict) -> float:  # relative distance of one member to the medians
        d = 0.0
        for g, s in out["girths_m"].items():
            if m["girths"].get(g, {}).get("value_m") is not None:
                d += abs(m["girths"][g]["value_m"] - s["median"]) / s["median"]
        if "total" in out["volumes_l"] and m.get("volumes"):
            d += abs(m["volumes"]["total_l"] - out["volumes_l"]["total"]["median"]) / out["volumes_l"]["total"]["median"]
        return d

    out["representative"] = str(fit_dirs[min(range(len(ms)), key=lambda i: dist(ms[i]))])
    return out


def run_ensemble(recording: str | Path, out_dir: str | Path, k: int = 3, workers: int | None = None,
                 argv: list[str] | None = None, progress=print) -> Path:
    """K members in parallel processes -> the representative fit folder (with ensemble.json)."""
    from .pipeline import PipelineError
    argv = list(argv or ["ensemble"])
    phases = [j / k for j in range(k)]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    progress(f"processing {k} keyframe sets in parallel (median of {k}; a few minutes)")
    results = []
    with ProcessPoolExecutor(max_workers=workers or k) as ex:
        futs = [ex.submit(_member, str(recording), str(out_dir), ph, argv) for ph in phases]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            progress(f"keyframe set {len(results)}/{k} " + (f"done ({Path(r['fit']).name})" if "fit" in r
                                                             else f"FAILED: {r['error']}"))
    results.sort(key=lambda r: r["phase"])
    ok = [Path(r["fit"]) for r in results if "fit" in r]
    if not ok:
        raise PipelineError("every keyframe set failed: " + "; ".join(r["error"] for r in results))
    ens = combine(ok)
    rep = Path(ens["representative"])
    doc = {"version": ENSEMBLE_VERSION, "k": k, "members": [
        {"bin_phase": r["phase"], "run": Path(r["run"]).name if r.get("run") else None,
         "fit": Path(r["fit"]).name if r.get("fit") else None, "error": r.get("error")} for r in results],
        "succeeded": len(ok), "spread_limits": SPREAD_LIMITS,
        **{key: v for key, v in ens.items() if key != "representative"},
        "representative": {"run": rep.parent.name, "fit": rep.name}}
    (rep / "ensemble.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    for d in ok:
        if d != rep:
            (d / "ensemble_member.json").write_text(json.dumps(
                {"representative": f"{rep.parent.name}/{rep.name}", "version": ENSEMBLE_VERSION}), encoding="utf-8")
    progress(f"median of {len(ok)} of {k} keyframe sets; shown body: {rep.parent.name}/{rep.name}")
    return rep


def _unit(name: str) -> str:
    return "posture_cm" if name.endswith("_cm") else "posture_deg"


def reported_measurements(fit_dir: str | Path) -> dict | None:
    """measurements.json of a fit, with ensemble medians in place of the member's own values when ensemble.json
    exists. Each replaced value carries "processing_spread"; a range above SPREAD_LIMITS adds a flag and marks the
    value not reliable. Without ensemble.json the file is returned unchanged (single run, spread unknown)."""
    fit_dir = Path(fit_dir)
    m = _read(fit_dir / "measurements.json")
    ens = _read(fit_dir / "ensemble.json")
    if m is None or ens is None:
        return m
    n = ens["succeeded"]
    note = f"median of {n} keyframe sets"

    def apply(target: dict, key: str, s: dict, limit: float, scale: float, unit: str, nd: int):
        target[key] = s["median"]
        target["processing_spread"] = {"min": s["min"], "max": s["max"], "range": s["range"], "n": s["n"],
                                       "note": note}
        if n < 2:
            target.setdefault("flags", []).append("processing spread unknown (only one keyframe set succeeded)")
        elif s["range"] * scale > limit:
            target.setdefault("flags", []).append(
                f"processing spread {s['range'] * scale:.{nd}f} {unit} > {limit} {unit} over {n} keyframe sets")
            target["reliability"] = "not reliable"

    for g, s in ens["girths_m"].items():
        if g in m["girths"]:
            apply(m["girths"][g], "value_m", s, SPREAD_LIMITS["girth_cm"], 100, "cm", 1)
    vol = m.get("volumes")
    if vol and "total" in ens["volumes_l"]:
        apply(vol, "total_l", ens["volumes_l"]["total"], SPREAD_LIMITS["volume_l"], 1, "L", 2)
        for part, s in ens["volumes_l"].items():
            if part != "total" and part in vol["parts"]:
                vol["parts"][part]["value_l"] = s["median"]
                vol["parts"][part]["processing_spread"] = {k: s[k] for k in ("min", "max", "range", "n")}
    if ens.get("height_m"):
        s = ens["height_m"]
        m["height_of_fitted_body_m"] = s["median"]
        m["height_processing_spread_m"] = {k: s[k] for k in ("min", "max", "range", "n")}
    post = m.get("posture")
    if post:
        for k, fields in ens["posture"].items():
            ind = post["indicators"].get(k)
            if not ind:
                continue
            for field, s in fields.items():
                ind[field] = s["median"]
            s = fields.get("value")
            if s:
                ind["processing_spread"] = {kk: s[kk] for kk in ("min", "max", "range", "n")}
                lim = SPREAD_LIMITS[_unit(k)]
                if n >= 2 and s["range"] > lim:
                    post.setdefault("flags", []).append(
                        f"{k}: processing spread {s['range']} > {lim} over {n} keyframe sets")
                    post["reliability"] = "not reliable"
    m["ensemble"] = {"version": ens["version"], "k": ens["k"], "succeeded": n,
                     "failed": [x for x in ens["members"] if x.get("error")], "note": note}
    return m

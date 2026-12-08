"""Body-scan jobs and results for the web app (plan 2026-12-07; pipeline in digitaltrack.bodyscan).

Job: finalized upload (Stray Scanner .zip) -> unpack a copy (archive.inspect_archives; the zip stays untouched) ->
stages 2-5 (run_stray) -> stages 6-7 (run_fit, measure) -> stage 8 report without BCM. One job at a time, in a
background thread. Job state is JSON in <jobs_dir>/<job_id>.json; jobs that were running when the server stopped are
marked failed ("interrupted").

Results are the fit folders under results/bodyscan/<recording>/run_<UTC>/fit_<UTC>, whether made here or with the CLI.
A scan id is "<recording>~<run>~<fit>"; ids are checked against a strict pattern and resolved inside the results root.
"""

from __future__ import annotations

import json
import re
import threading
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .readings import Reading, ReadingStore
from .storage import UploadNotFound, UploadStore

_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}~run_\d{8}T\d{6}Z~fit_\d{8}T\d{6}Z$")
_REPORT = re.compile(r"^report_\d{8}T\d{6}Z$")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def results_name(recording: Path) -> str:
    """Folder name for a recording's results (results/bodyscan/<name>/run_.../fit_...): its Stray folder name, made
    safe for scan ids. Used for writing and for deleting, so both always agree."""
    return (re.sub(r"[^A-Za-z0-9_.-]", "_", Path(recording).name).strip(".") or "recording")[:80]


def default_runner(recording: Path, out_dir: Path, subject_id: str, progress: Callable[[str], None]) -> Path:
    """Stages 2-8 on one Stray recording; runs go to out_dir (results root / results_name). Returns the fit folder."""
    from ..bodyscan.pipeline import run_fit, run_stray
    from ..bodyscan.report import write_report

    run_dir = run_stray(recording, out_dir, argv=["web", "scan"], progress=progress)
    log = _read(run_dir / "run_log.json")
    if log["status"] not in ("pass", "warn"):
        raise RuntimeError(f"stage 5 status {log['status']}: {log.get('error') or 'see run_log.json'}")
    fit_dir = run_fit(run_dir, argv=["web", "scan"], progress=progress)
    write_report(fit_dir, subject_id=subject_id or None)
    return fit_dir


class ScanRequest(BaseModel):
    upload_id: str = Field(min_length=1, max_length=80)
    subject_id: str = Field(default="", max_length=40, pattern=r"^[A-Za-z0-9_-]*$")


class ReportRequest(BaseModel):
    reading_id: str | None = Field(default=None, max_length=80)
    subject_id: str = Field(default="", max_length=40, pattern=r"^[A-Za-z0-9_-]*$")
    scan_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class ScanManager:
    def __init__(self, uploads: UploadStore, jobs_dir: Path, results_root: Path, runner=None, inline: bool = False):
        self.uploads, self.jobs_dir, self.results_root = uploads, Path(jobs_dir), Path(results_root)
        self.runner = runner or default_runner
        self.inline = inline
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._queue: list[str] = []
        self._worker: threading.Thread | None = None
        for p in self.jobs_dir.glob("*.json"):  # nothing survives a restart half-done
            j = _read(p)
            if j and j["status"] in ("queued", "running"):
                j.update(status="failed", error="interrupted (server stopped)", finished=_now())
                p.write_text(json.dumps(j, indent=2), encoding="utf-8")

    # -- jobs ------------------------------------------------------------------------------------------------------
    def _save(self, j: dict) -> None:
        (self.jobs_dir / f"{j['id']}.json").write_text(json.dumps(j, indent=2), encoding="utf-8")

    def job(self, jid: str) -> dict:
        if not re.fullmatch(r"j_[0-9a-f]{12}", jid) or not (self.jobs_dir / f"{jid}.json").is_file():
            raise KeyError(jid)
        return _read(self.jobs_dir / f"{jid}.json")

    def jobs(self) -> list[dict]:
        return sorted((_read(p) for p in self.jobs_dir.glob("*.json")), key=lambda j: j["created"], reverse=True)

    def submit(self, upload_id: str, subject_id: str) -> dict:
        up = self.uploads.get(upload_id)  # UploadNotFound -> 404
        if up["status"] != "complete":
            raise ValueError("upload is not finalized yet")
        j = {"id": f"j_{uuid.uuid4().hex[:12]}", "upload_id": upload_id, "subject_id": subject_id,
             "status": "queued", "created": _now(), "progress": [], "scan_id": None, "error": None}
        self._save(j)
        if self.inline:
            self._run(j["id"])
            return self.job(j["id"])
        with self._lock:
            self._queue.append(j["id"])
            if not self._worker or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._loop, daemon=True)
                self._worker.start()
        return j

    def _loop(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    return
                jid = self._queue.pop(0)
            self._run(jid)

    def _run(self, jid: str) -> None:
        from ..rgbd.stray import find_stray_dirs
        from .archive import inspect_archives

        j = self.job(jid)
        j.update(status="running", started=_now())
        self._save(j)

        def progress(msg: str) -> None:
            j["progress"] = (j["progress"] + [f"{_now()} {msg}"])[-60:]
            self._save(j)

        try:
            progress("unpacking the upload (a copy; the zip is not changed)")
            inspect_archives(self.uploads.data_dir / j["upload_id"])
            recs = find_stray_dirs(self.uploads.data_dir / j["upload_id"] / "extracted")
            if len(recs) != 1:
                raise ValueError(f"expected one Stray Scanner recording in the zip, found {len(recs)}")
            fit_dir = Path(self.runner(recs[0], self.results_root / results_name(recs[0]), j["subject_id"], progress))
            j.update(status="done", scan_id=self.scan_id(fit_dir))
        except Exception as e:  # noqa: BLE001  (reported to the user, never hidden)
            j.update(status="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        j["finished"] = _now()
        self._save(j)

    # -- results ---------------------------------------------------------------------------------------------------
    def scan_id(self, fit_dir: Path) -> str:
        fit_dir = Path(fit_dir).resolve()
        return "~".join(fit_dir.relative_to(self.results_root.resolve()).parts)

    def fit_dir(self, scan_id: str) -> Path:
        if not _ID.fullmatch(scan_id):
            raise KeyError(scan_id)
        d = (self.results_root / Path(*scan_id.split("~"))).resolve()
        if self.results_root.resolve() not in d.parents or not (d / "measurements.json").is_file():
            raise KeyError(scan_id)
        return d

    def summary(self, d: Path) -> dict:
        m = _read(d / "measurements.json") or {}
        fl = _read(d / "fit_log.json") or {}
        g = m.get("girths", {})
        return {"id": self.scan_id(d), "recording": d.parent.parent.name, "run": d.parent.name, "fit": d.name,
                "fit_version": (fl.get("stage_6_fit") or {}).get("fit_version"),
                "girths_cm": {k: (None if v.get("value_m") is None else round(v["value_m"] * 100, 1))
                              for k, v in g.items()},
                "reliability": sorted({v.get("reliability", "not assessed") for v in g.values()}),
                "volume_total_l": (m.get("volumes") or {}).get("total_l"),
                "height_cm": None if m.get("height_of_fitted_body_m") is None
                else round(m["height_of_fitted_body_m"] * 100, 1),
                "has_report": any(_REPORT.fullmatch(p.name) for p in d.iterdir() if p.is_dir())}

    def scans(self) -> list[dict]:
        if not self.results_root.is_dir():
            return []
        out = [self.summary(p.parent) for p in self.results_root.glob("*/run_*/fit_*/measurements.json")]
        return sorted(out, key=lambda s: s["fit"], reverse=True)

    def detail(self, scan_id: str) -> dict:
        d = self.fit_dir(scan_id)
        run_log = _read(d.parent / "run_log.json") or {}
        fl = _read(d / "fit_log.json") or {}
        f5 = (run_log.get("stages") or {}).get("5_fusion") or {}
        s6 = fl.get("stage_6_fit") or {}
        reports = sorted(p.name for p in d.iterdir() if p.is_dir() and _REPORT.fullmatch(p.name))
        return {**self.summary(d), "measurements": _read(d / "measurements.json"),
                "stage5": {"status": run_log.get("status"), "checks": f5.get("checks", []),
                           "split_half": f5.get("split_half")},
                "fit_check": {k: s6.get(k) for k in ("fit_version", "residual_scan_to_body_mm", "heading", "extent_check_mm",
                                               "scale", "phenotype_note")},
                "facing": fl.get("facing"), "reports": reports,
                "latest_report": _read(d / reports[-1] / "report.json") if reports else None}


def make_scans_router(mgr: ScanManager, readings: ReadingStore) -> APIRouter:
    r = APIRouter(prefix="/api/scans")

    def _fit(scan_id: str) -> Path:
        try:
            return mgr.fit_dir(scan_id)
        except KeyError:
            raise HTTPException(404, "scan not found")

    @r.post("", status_code=202)
    def submit(req: ScanRequest):
        try:
            return mgr.submit(req.upload_id, req.subject_id)
        except UploadNotFound:
            raise HTTPException(404, "upload not found")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @r.get("/jobs")
    def jobs():
        return [{k: v for k, v in j.items() if k != "trace"} for j in mgr.jobs()]

    @r.get("/jobs/{jid}")
    def job(jid: str):
        try:
            return mgr.job(jid)
        except KeyError:
            raise HTTPException(404, "job not found")

    @r.get("")
    def scans():
        return mgr.scans()

    @r.get("/{scan_id}")
    def detail(scan_id: str):
        _fit(scan_id)
        return mgr.detail(scan_id)

    @r.get("/{scan_id}/avatar.ply")
    def avatar(scan_id: str):
        return FileResponse(_fit(scan_id) / "avatar.ply", media_type="application/octet-stream")

    @r.get("/{scan_id}/report/{name}/report.html")
    def report_html(scan_id: str, name: str):
        p = _fit(scan_id) / name / "report.html"
        if not _REPORT.fullmatch(name) or not p.is_file():
            raise HTTPException(404, "report not found")
        return FileResponse(p, media_type="text/html")

    @r.post("/{scan_id}/report", status_code=201)
    def make_report(scan_id: str, req: ReportRequest):
        """New report for this scan, with the chosen BCM reading (shown as stored; nothing computed)."""
        from ..bodyscan.report import write_report

        d = _fit(scan_id)
        bcm = None
        if req.reading_id:
            rec = next((x for x in readings.get()["readings"] if x["id"] == req.reading_id), None)
            if rec is None:
                raise HTTPException(404, "reading not found")
            bcm = d / "bcm_reading.json"  # the one reading as JSON, beside the fit (load_bcm reads it as is)
            bcm.write_text(json.dumps(Reading(**{k: rec[k] for k in Reading.model_fields if k in rec}).model_dump()),
                           encoding="utf-8")
        try:
            out = write_report(d, bcm_path=bcm, subject_id=req.subject_id or None, scan_date=req.scan_date)
        except ValueError as e:
            raise HTTPException(422, str(e))
        return {"report": out.name, "url": f"/api/scans/{scan_id}/report/{out.name}/report.html",
                "data": _read(out / "report.json")}

    return r

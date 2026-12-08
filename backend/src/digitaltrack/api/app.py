"""FastAPI app (local use only): Stray Scanner uploads -> body-scan jobs -> results and reports, plus BCM readings.

Run:  dt serve            (http://127.0.0.1:8000; serves the built frontend if frontend/dist exists)
Dev:  dt serve + `npm run dev` in frontend/ (Vite proxies /api to port 8000)
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .. import __version__
from .archive import inspect_archives
from .readings import ReadingStore, make_readings_router
from .scans import ScanManager, make_scans_router
from .storage import UploadError, UploadNotFound, UploadStore

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "real" / "uploads"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
DEFAULT_RESULTS = REPO_ROOT / "results" / "bodyscan"  # same folder as the CLI (dt scan-fuse --out results/bodyscan)
MAX_FILE_BYTES = 20 * 1024**3  # 20 GiB per file; local machine


class UploadMetadata(BaseModel):
    label: str = Field(min_length=1, max_length=80, description="short description; no personal names")
    contains_person: bool = Field(default=True, description="a person is visible in the recording")
    consent_confirmed: bool = Field(default=False, description="required when contains_person: consent obtained "
                                                                "under the team's process")
    subject_id: str = Field(default="", max_length=40, pattern=r"^[A-Za-z0-9_-]*$",
                            description="pseudonymous subject ID only; never a name")
    device_model: str = Field(default="", max_length=80)
    capture_app: str = Field(default="Stray Scanner", max_length=60)
    notes: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def consent_for_people(self) -> "UploadMetadata":
        if self.contains_person and not self.consent_confirmed:
            raise ValueError("recordings with a person need consent confirmed under your team's process")
        return self


class ExpectedFile(BaseModel):
    path: str = Field(min_length=1, max_length=1024)
    size: int = Field(ge=0)


class FinalizeRequest(BaseModel):
    files: list[ExpectedFile] = Field(min_length=1, max_length=200_000)


def create_app(data_dir: str | Path | None = None, *, serve_frontend: bool = True, results_dir: str | Path | None = None,
               scan_runner=None, scans_inline: bool = False) -> FastAPI:
    store = UploadStore(Path(data_dir or os.environ.get("DIGITALTRACK_UPLOAD_DIR", DEFAULT_DATA_DIR)))
    app = FastAPI(title="DIGITAL-TRACK body scan", version=__version__)
    app.state.store = store
    readings = ReadingStore(store.data_dir.parent / "readings.json")
    app.state.scans = ScanManager(store, store.data_dir.parent / "scan_jobs",
                                  Path(results_dir or os.environ.get("DIGITALTRACK_RESULTS_DIR", DEFAULT_RESULTS)),
                                  runner=scan_runner, inline=scans_inline)
    app.include_router(make_readings_router(readings))
    app.include_router(make_scans_router(app.state.scans, readings))

    def _call(fn, *a):
        try:
            return fn(*a)
        except UploadNotFound:
            raise HTTPException(404, "upload not found")
        except UploadError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__}

    @app.get("/api/uploads")
    def list_uploads():
        return store.list()

    @app.post("/api/uploads", status_code=201)
    def create_upload(meta: UploadMetadata):
        return {"id": store.create(meta.model_dump())}

    @app.get("/api/uploads/{upload_id}")
    def get_upload(upload_id: str):
        return _call(store.get, upload_id)

    @app.post("/api/uploads/{upload_id}/inspect")
    def inspect(upload_id: str):
        """Unpack the upload's zip files into a derived copy and describe them (no format interpretation)."""
        if _call(store.get, upload_id)["status"] != "complete":
            raise HTTPException(409, "upload is not finalized yet")
        return _call(inspect_archives, store.data_dir / upload_id)

    @app.put("/api/uploads/{upload_id}/files")
    async def put_file(upload_id: str, request: Request, path: str = Query(min_length=1, max_length=1024)):
        try:
            return await store.write_file(upload_id, path, request.stream(), MAX_FILE_BYTES)
        except UploadNotFound:
            raise HTTPException(404, "upload not found")
        except UploadError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/uploads/{upload_id}/finalize")
    def finalize(upload_id: str, req: FinalizeRequest):
        return _call(store.finalize, upload_id, [f.model_dump() for f in req.files])

    @app.delete("/api/uploads/{upload_id}", status_code=204)
    def discard(upload_id: str, permanently: bool = False):
        """Without `permanently`: discard an unfinished transfer only. With it: delete the upload (raw files
        included) and the scan results of the recording it contains. The web page asks the user to confirm first."""
        if not permanently:
            return _call(store.discard, upload_id)
        import shutil

        from ..rgbd.stray import find_stray_dirs
        from .scans import results_name
        recs = find_stray_dirs(store.data_dir / upload_id / "extracted") if (store.data_dir / upload_id).is_dir() else []
        _call(store.delete, upload_id)
        for r in recs:
            res = app.state.scans.results_root / results_name(r)
            if res.is_dir() and app.state.scans.results_root.resolve() in res.resolve().parents:
                shutil.rmtree(res, ignore_errors=True)

    if serve_frontend and FRONTEND_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{_path:path}", include_in_schema=False)
        def spa(_path: str):
            return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-cache"})  # new builds show up

    return app

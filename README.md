# DIGITAL-TRACK: 360° body scanning POC

A local web application that turns one **Stray Scanner** recording (RGB video + LiDAR depth + confidence +
odometry/IMU, exported from a LiDAR iPad/iPhone) of a person turning 360° in front of a fixed device into a metric
3D body surface, a fitted digital human, and shape/posture measurements with a status. The scan assists a
body composition monitor (BCM); it does not replace it. The device is only a sensor; there is no native iPad app.
Primary pipeline: Stray export -> load + format checks -> IMU vertical + floor -> subject masks (depth vs empty
scene, sharpened with RGB) -> body-feature pose graph -> two-pass TSDF with free-space culling -> mesh QC ->
measurement -> quality report. **Secondary:** ordinary Camera-app RGB video (turntable / silhouette carving).
Project rules and direction: [CLAUDE.md](CLAUDE.md).

**Status:** The Stray depth path runs end to end on real recordings (CLI and web upload). Implemented: Stray
loader, tracked RGB-D pipeline, mesh QC + refined-mesh gate, measurement engine, surface confidence, recording
check, template avatar, local web app (FastAPI + React/three.js), synthetic test data. **Not done:** scale
validation with a known-size reference, object/mannequin/human validation, BCM integration. **No accuracy claim
exists for the real system**; synthetic numbers come from virtual sensors against analytic geometry. Details:
[docs/architecture.md](docs/architecture.md).

## Repository layout

```text
schemas/            JSON Schemas (single source of truth for the data contract)
docs/               architecture, dataset_spec, capture_protocol, measurement_definitions, validation_protocol
backend/            Python package `digitaltrack` (src/), tests/, pyproject.toml
frontend/           React + Vite + three.js upload / result / avatar pages (served by `dt serve`)
validation/         study configs + analysis
tools/              synthetic demos, mesh comparison
data/synthetic/     generated synthetic sessions (git-ignored)
data/real/          real recordings, uploads and runs (git-ignored; never commit)
```

The web app is local only: see [frontend/README.md](frontend/README.md) (`dt serve`). SQLite, authentication and
longitudinal history are not built yet.

## Windows setup (PowerShell)

Requires Python 3.11 (`py -0p` should list 3.11). From the repository root:

```powershell
py -3.11 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -e "backend[dev]"
```

Video ingest also needs `ffprobe`/`ffmpeg` on PATH (for example `winget install Gyan.FFmpeg`).

Optional: activate the venv (`backend\.venv\Scripts\Activate.ps1`; if scripts are blocked run
`Set-ExecutionPolicy -Scope Process Bypass` first). All commands below also work without activating, by
calling `backend\.venv\Scripts\python.exe` directly, which is what is shown.

## Run the tests

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q                  # everything (~4-5 min)
.\.venv\Scripts\python.exe -m pytest -q -m "not slow"    # skip the TSDF reconstruction tests
.\.venv\Scripts\python.exe -m pytest tests\unit -q       # fast unit tests only
```

Expected: all pass, plus 1 `xfail`, a documented known limitation (the quality gate cannot yet detect a bad
turntable calibration along the camera line of sight). A `PytestRemovedIn10Warning` from Open3D's bundled
`dash` plugin is harmless.

## Synthetic reconstruction demo

From the repository root:

```powershell
backend\.venv\Scripts\python.exe tools\synthetic_demo.py
```

Renders 9 synthetic depth scans (clean, noisy, angle-error, calibration-error, few-view), validates each,
reconstructs it, and prints dimensional error against analytic truth. Output is in `data\synthetic\demo\`.

## CLI

Stray Scanner recording (primary path). Both arguments are **unpacked** recording folders (not zips): the
subject turning, and the empty scene from the same mount. The recordings are only read.

```powershell
backend\.venv\Scripts\dt.exe reconstruct-stray-tracked <subject_folder> --background <empty_scene_folder>
# writes data\real\processing\<run_id>\ (meshes, quality_report.json, report.html, run_log.json)
backend\.venv\Scripts\dt.exe reconstruct-stray <subject_folder>    # texture-guided variant, no empty scene
```

Synthetic sessions:

```powershell
backend\.venv\Scripts\dt.exe synth --shape torso --out data\synthetic\torso1 --noise-mm 3 --dropout 0.05
backend\.venv\Scripts\dt.exe validate data\synthetic\torso1
backend\.venv\Scripts\dt.exe reconstruct data\synthetic\torso1      # writes data\synthetic\torso1\processing\<run_id>\
```

`--shape` is `cylinder`, `ellipse` or `torso`. Existing session directories are never overwritten.

## Data safety

Uploaded recordings (Stray zips, videos) are stored byte-for-byte, read-only and SHA-256 checksummed; a zip is
unpacked into a separate derived copy. Stray depth is read as uint16 mm and converted to float32 metres; extracted
frames are lossless. Reconstruction only writes under `processing/<run_id>/`. Never commit scan data or videos;
`.gitignore` excludes `data/`, `scans/`, `results/`, `scan_*/`, videos, meshes and weights.

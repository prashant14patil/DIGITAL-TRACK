# DIGITAL-TRACK: LiDAR iPad body scan next to the Tanita BCM

A Visbody-like report for a clinic that uses the **Tanita BCM**: a 360° LiDAR iPad scan gives a 3D avatar, girths,
segment volumes and posture. The BCM remains the only source of body composition. The iPad only captures (Stray
Scanner). All processing runs in Python on a laptop or server.

The base documents are [docs/plan/technical_plan.md](docs/plan/technical_plan.md) and
[docs/plan/stack_research.md](docs/plan/stack_research.md). Project rules: [CLAUDE.md](CLAUDE.md).

## Pipeline

| stage | what | code |
|---|---|---|
| 1 | Stray Scanner recording (RGB video, LiDAR depth, odometry, IMU) | `rgbd/stray.py` |
| 2-5 | keyframes, person segmentation, point clouds, 360° fusion | `bodyscan/` (`dt scan-fuse`) |
| 6 | fit the Anny body model (Apache-2.0) in PyTorch | `bodyscan/fit.py` (`dt scan-fit`) |
| 7 | girths, segment volumes, posture | `bodyscan/measure.py` (`dt scan-measure`) |
| 8 | report with one Tanita BCM reading | `bodyscan/report.py` (`dt scan-report`) |
| 2-7 ×K | median of K keyframe sets + processing spread (web default K=3) | `bodyscan/ensemble.py` (`dt scan-run`) |

The status, the measured limits and the quality flags are in [docs/bodyscan_pipeline.md](docs/bodyscan_pipeline.md).
**No accuracy claim exists yet.** The tape-measure comparison is still to do
([docs/capture_and_tape_protocol.md](docs/capture_and_tape_protocol.md), `dt scan-validate`). Until then, quote no
accuracy better than the published ±3 cm for iPad LiDAR.

## Repository layout

```text
backend/       Python package `digitaltrack` (src/), tests/, tools/licence_report.py
  bodyscan/    stages 2-8 + validation
  rgbd/        Stray Scanner reader, feature tracking, upload checks
  api/         FastAPI: uploads, scan jobs and results, BCM readings
frontend/      React + Vite + three.js web app (served by `dt serve`)
capture-app/   draft Swift Playgrounds capture app (untested)
docs/          plan, pipeline status, capture/tape protocol, licence register, outreach drafts
data/, results/  local scan data and results (git-ignored; never commit)
```

## Windows setup (PowerShell)

Requires Python 3.11. From the repository root:

```powershell
py -3.11 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -e "backend[dev]"
cd frontend; npm install; npm run build; cd ..
```

Decoding `rgb.mp4` also needs `ffmpeg`/`ffprobe` on PATH. The dev build is GPL: do not ship it (see
[docs/licence_register.md](docs/licence_register.md)).

## Use

Web app: `backend\.venv\Scripts\dt.exe serve`, then open http://127.0.0.1:8000. In the app: upload the zip, the scan
runs, view the results, then make a report with a BCM reading. See [frontend/README.md](frontend/README.md).

CLI (an unpacked Stray folder; it is only read):

```powershell
backend\.venv\Scripts\dt.exe scan-run <stray_folder> --out results\bodyscan\<rec> --k 3   # all of stages 2-7, median of 3
backend\.venv\Scripts\dt.exe scan-fuse <stray_folder> --out results\bodyscan
backend\.venv\Scripts\dt.exe scan-fit results\bodyscan\<rec>\run_<UTC>
backend\.venv\Scripts\dt.exe scan-report results\bodyscan\<rec>\run_<UTC>\fit_<UTC> --bcm reading.csv
backend\.venv\Scripts\dt.exe scan-validate sheet.csv --out results\validation\round1
```

## Tests

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q
```

## Data safety

Uploaded zips are stored byte-for-byte, read-only and SHA-256 checksummed. Processing works on an unpacked copy.
Use pseudonymous subject IDs only. Never commit `data/`, `scans/` or `results/`.

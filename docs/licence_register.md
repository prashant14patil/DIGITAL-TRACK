# Dependency licence register (new-plan pipeline)

CLAUDE.md "Licence rules": keep a dependency licence register; ship MIT/Apache notices; mark changed Apache-2.0
files. This covers the code built since 2026-12-07 (`digitaltrack/bodyscan`, the Stray adapter and helpers it
uses, the readings importer, `capture-app/`).

- Checked 2026-12-08 against the installed `backend/.venv`.
- Regenerate the raw list with `backend/.venv/Scripts/python backend/tools/licence_report.py` (run from
  `backend/`). That list holds the declared metadata; this file records what was read.
- Not legal advice. Have the client's legal team confirm before shipping.

## Used directly by the pipeline

| component | version | licence | checked how | notes |
|---|---|---|---|---|
| Anny body model (code) | 0.6.2 | Apache-2.0 | LICENSE file read | NAVER. Default topology only; the non-commercial SMPL/SMPL-X archive download is blocked in `fit.guard_noncommercial()` |
| Anny assets `anny/data/mpfb2` | 0.6.2 | CC0 1.0 | LICENSE.md read | MakeHuman/MPFB2-derived mesh data |
| NVIDIA Warp (`warp-lang`, Anny skinning) | 1.20.0 | Apache-2.0 | metadata + licence files listed | bundles third-party licences (Gaia, appdirs, ...) |
| PyTorch (`torch`) | 2.15.0 (CPU) | BSD-3-Clause (PyTorch itself) + bundled parts: Apache-2.0, Apache-2.0 WITH LLVM-exception, BSD-2, BSL-1.0, ISC, MIT, Zlib | License-Expression + LICENSE read | all permissive; ship the dist-info licence files |
| roma | 1.8.0 | BSD-3-Clause | metadata | has a NOTICE file: ship it |
| Open3D | 0.20.0 | MIT | metadata (classifier) | pulls in dash, flask, plotly, ipywidgets (all MIT/BSD); not used by our code |
| OpenCV (`opencv-contrib-python`) | 5.1.0.95 | Apache-2.0 | LICENSE.txt, LICENSE-3RD-PARTY.txt | wheel bundles **FFmpeg under LGPL-2.1**: ship LICENSE-3RD-PARTY.txt. Only main-module features are used (SIFT, Haar, imgproc); `opencv-python` would do |
| OpenCV Haar cascade `haarcascade_frontalface_default.xml` | (in OpenCV) | Intel License Agreement (BSD-3-style) | header read | a binary distribution must reproduce the notice |
| trimesh | 5.2.2 | MIT | LICENSE.md listed, classifier | was "unverified" in CLAUDE.md: now verified |
| shapely (bundles GEOS) | 2.2.0 | BSD-3-Clause (GEOS: LGPL-2.1) | licence files listed (LICENSE_GEOS) | GEOS is a dynamically linked LGPL library inside the wheel: ship LICENSE_GEOS |
| NumPy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib ... | metadata | |
| SciPy | 1.17.1 | BSD-3-Clause | metadata | |
| networkx | 3.6.1 | BSD-3-Clause | metadata | via trimesh |
| pydantic / pydantic-core | 2.14.4 / 2.50.5 | MIT | metadata | readings model |
| FastAPI, Starlette, uvicorn | 0.165 / 1.10 / 0.54 | MIT / BSD-3 / BSD-3 | metadata | imported via `api/readings.py` and `cli.py`; not needed by the scan itself |

Transitive packages (about 60, all from the report): MIT, BSD-2/3, Apache-2.0, PSF-2.0, MIT-CMU (Pillow) and
**MPL-2.0 (certifi)**. MPL-2.0 is file-level copyleft: fine unmodified, ship its licence.

## External programs

| program | licence | status |
|---|---|---|
| **ffmpeg** (decodes `rgb.mp4`, `rgbd/stray.iter_rgb_frames`) | dev machine: gyan.dev "full" build 9.0.2, configured `--enable-gpl --enable-version3` with libx264/libx265, so **GPL-3.0** | Run as a separate program, not linked: fine for development. **Do not ship this build.** For the product, ship an LGPL-only, decode-only ffmpeg build (no `--enable-gpl`), or decode with the FFmpeg already bundled in OpenCV (LGPL). Note: ffmpeg is needed for the hidden first packet (`-ignore_editlist`) |
| Stray Scanner (iPad app) | MIT | capture only, not shipped |

## Our own code

- `digitaltrack/bodyscan/*`, `capture-app/DTCapture.swiftpm` (Apple frameworks only: ARKit, AVFoundation,
  CoreMotion, ImageIO, SwiftUI).
- No Apache-2.0 source files are copied or changed, so there is nothing to mark as changed.

## Not in the product (CLAUDE.md list, still applies)

- SMPL, SMPL-X, STAR, SUPR, SKEL, the Anny "smplx" topology, SMPLify-X, VIBE, PARE, IP-Net, LoopReg, PTF, OpenPose,
  BundleFusion, SMPL-Anthropometry.
- None of these is imported. The Anny non-commercial download is blocked at runtime.

## Still unverified (CLAUDE.md)

MediaPipe, MMPose/RTMPose and the MHR weights: not used, so not checked. Read their LICENSE files before adopting
any of them.

## To do before shipping

1. Replace the GPL ffmpeg with an LGPL decode-only build (or decode via OpenCV), and record its exact configure line
   here.
2. Collect every LICENSE and NOTICE file listed by `tools/licence_report.py` into a THIRD_PARTY_NOTICES file in the
   distribution (roma, requests and retrying have NOTICE files; OpenCV and shapely ship LGPL component licences).
3. Consider `opencv-python` instead of `opencv-contrib-python` (same licence, fewer modules).

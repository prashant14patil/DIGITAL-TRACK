# CLAUDE.md

This file is the single source of truth for project scope and direction.
Current implementation status: [docs/architecture.md](docs/architecture.md).

## Project (direction updated 2026-12-01; supersedes the 2026-11-23 RGB-video/turntable text)

A **web application** that turns one **Stray Scanner** recording (RGB video + LiDAR depth + odometry/IMU, exported
as a `.zip` from the iPad app) of a person **turning themselves 360 degrees** in front of a fixed iPad into:

1. a **measuring mesh** (metric, unmodified geometry; every number comes from it),
2. a **digital human**: an open-licensed template body fitted to that mesh, close to the real person, for viewing,
   landmarks, left/right and pose normalisation (never a source of numbers),
3. **shape, posture and symmetry measurements**, each with a status,
4. **findings**: measurements compared with published screening thresholds and with the person's own earlier scans,
   with a non-diagnostic suggestion ("consider discussing with a clinician"), shown only when validation allows,
5. later: **BMI / body-composition readings** (Tanita/BCM) shown next to the geometry as a separate source.

Goal: **measurement accuracy and repeatability first**; the avatar look matters but never changes a number.
Plan and milestones: [docs/poc_plan_digital_human_health.md](docs/poc_plan_digital_human_health.md).

**The iPad is only a sensor.** It is not the application platform. Ordinary Camera-app RGB video
(silhouette carving) remains a **fallback** path.

## Project rules (client brief, 2026-12-03)

- Client: Tanita. The scan **assists** the body composition monitor (BCM); it does not replace it. The BCM stays
  the core measurement; geometry is shown next to it as a separate source.
- **Stray Scanner depth is the primary path** (RGB + LiDAR depth + confidence + odometry/IMU). The RGB-video /
  turntable path is secondary.
- Never modify raw recordings (uploaded zips, unpacked Stray folders, videos). Experiments work on copies.
- `data/`, `scans/` and `results/` are never committed (see `.gitignore`).
- Every reported number comes from a real run (logged command, run folder, `run_log.json`), never a
  placeholder, estimate or remembered value. If a file or field is missing, fail with a clear error.
- Keep all tests passing; run the full suite after each change set and report the result line.

## Hard boundaries

- No native iPad app. Swift, SwiftUI, ARKit and Xcode are never requirements. Capture uses an existing
  third-party app (Stray Scanner) and its export format, checked at load time.
- No turntable: the subject turns themselves. Subject poses come from the body (RGB features lifted by depth,
  pose graph), not from ARKit odometry (the iPad is static) and not from an assumed constant speed.
- LiDAR depth is metric but coarse (256x192) and its scale is **not validated**: a known-size reference in the
  capture is required before accuracy claims; scale uncertainty is reported with every measurement.
- Never claim geometry measures body fat, visceral fat, muscle or any internal composition. Composition values
  come only from a body-composition device, stored as a separate source.
- Findings are **wellness / screening observations**, never a diagnosis: no disease named as the person's
  condition, no clinical value (Cobb angle, fat mass) estimated from shape. Regulatory advice is required before
  findings reach patients (FDA general-wellness / CDS, EU MDR Rule 11).
- Every result is labelled `measured`, `estimated`, `unreliable` or `unavailable` (see "Result status").

## Workflow

1. **Capture**: Stray Scanner on a fixed iPad; an empty-scene recording, then the person turning slowly once
   (protocol below), with a known-size reference visible.
2. **Upload**: the `.zip` is uploaded in the web app with session metadata (pseudonymous subject ID, clothing,
   optional sex and ethnicity group for threshold selection).
3. **Ingest**: original zip stored unchanged (read-only, SHA-256); an unpacked derived copy is audited
   (frame counts, hidden first RGB frame, intrinsics, gravity).
4. **Recording check**: resolution, body in frame, arms/legs apart, stillness, turn duration.
5. **Reconstruct**: RGB-sharpened subject masks, subject poses, two-pass TSDF, mesh QC, gated refined mesh.
6. **Measure**: geometric measurement engine on the measuring mesh (shape, posture, symmetry).
7. **Digital human**: template fitted to the measuring mesh; deviation reported per region.
8. **Quality**: per-scan and per-measurement checks; reject/flag poor scans.
9. **Findings**: rules (versioned data) applied to measurements that pass their gates; trend rules over the
   subject's compatible earlier scans.
10. **Visualize**: avatar, measurement overlays, statuses, findings, quality report, history.
11. **Body composition** (next): readings linked to scans by subject and date; BMI and weight-dependent indices.

## Architecture

```text
Browser (frontend)                         Backend (Python)
  upload + session metadata  ── HTTP ──►   API service (thin)
  job status (polling/SSE)   ◄──────────     ├─ storage: scan_<id>/ (raw video immutable)
  3D viewer + measurements   ◄──────────     ├─ job queue ─► worker runs `digitaltrack` pipeline
  quality report, downloads                  └─ metadata DB (sessions, jobs, results index)

digitaltrack pipeline (framework-agnostic library + `dt` CLI; the API only calls it):
  input adapters ─► session dataset ─► calibration ─► segmentation ─► reconstruction backends
  (stray_rgbd*,      (scan_<id>/)      (intrinsics,    (masks)         (tsdf_depth*, visual_hull, mvs)
   video_rgb,                           gravity, poses,                     │
   synthetic)                           scale)                              ▼
                                                     quality ◄── mesh + point cloud ──► measurement
                                                        └──────► reports (JSON) ◄────────┘
  * = primary path
```

**Frontend responsibilities**
- Upload large `.MOV`/`.MP4` files (resumable/chunked), capture session metadata: pseudonymous subject ID,
  clothing, posture, rig/calibration ID, protocol version, and for validation runs the reference dimensions.
- Show job progress per pipeline stage and failures with their reason.
- 3D viewer (e.g. three.js) of a **display copy** of the mesh, measurement slices/landmarks overlaid,
  regions coloured by status (measured / estimated / unreliable / unobserved).
- Measurement table with units, status, definition/algorithm version; quality report; downloads.
- Later: longitudinal history per subject.
- Never computes measurements; never shows a number without its status.

**Backend responsibilities**
- API: accept uploads, create sessions, enqueue jobs, serve status, results and display assets.
- Worker: run the pipeline outside the request cycle (processing takes minutes).
- Storage: raw and derived artifacts separated; derived data regenerable from raw + logged parameters.
- All geometry, calibration, measurement and quality logic lives in `digitaltrack`, testable without the web
  layer. The CLI and the API run the same code.
- Display assets (decimated GLB, H.264 preview proxy for browsers that cannot play HEVC) are derived,
  labelled display-only, and never used for measurement.

Proposed stack (needs approval before implementation): FastAPI, a simple job queue (start in-process or
file-backed; no extra services until needed), SQLite for metadata, React + Vite + three.js frontend.
First deployment: local machine (Windows), no third-party hosting of body data.

## Reconstruction approach (RGB-D primary)

Fixed camera + self-rotating subject: only subject pixels move. Subject poses come from the body: RGB SIFT
features lifted by confidence-2 depth, 4-DOF (yaw about gravity + translation) pose graph with loop closure. Gravity
comes from the IMU. Masks come from depth vs the empty scene, sharpened with RGB.

| Method | Decision | Notes |
|---|---|---|
| Open3D TSDF fusion of Stray depth | **Primary** | `rgbd/tracked.py`; two-pass with free-space culling (removes, never fills). |
| Screened Poisson refined mesh | Gated display/measurement candidate | Accepted only if it reproduces the measuring mesh (deviation, coverage, measurements). |
| Silhouette carving / visual hull from RGB video | Fallback | Over-estimates concavities; flag affected measurements. |
| Custom geometric anthropometry | **Primary measurement engine** | Cross-sections, circumferences, height, posture, symmetry, profiles. |
| Template body fit (MakeHuman CC0; Anny, Apache-2.0, under evaluation) | Digital human, landmark aid | Never a measurement source. SMPL/SMPL-X not used (licence). |
| Gaussian-splat / photoreal avatar | Research, display only | Never in the measurement path. |
| HMR 2.0 / any image-to-mesh model | Never the measurement engine | Plausible mesh != dimensional accuracy. |

Promote any learned model into the measurement path only if it improves independently measured accuracy and
repeatability on our rig and protocol. A different architecture must state the measured limitation it solves
and how it will be validated against the current baseline.

## Non-negotiable rules

- **Raw is immutable**: original uploaded video stored byte-for-byte, read-only, checksummed. Extracted frames
  are lossless (PNG), with extraction parameters logged. Depth (if ever present) is lossless float32 metres;
  smoothed data never overwrites raw.
- Never present hole-filled, carved-over or model-generated geometry as measured; mark estimated regions.
- Never infer body fat, visceral fat, muscle or internal composition from geometry.
- Subject poses (turn angle per view) are first-class inputs, solved from the body and logged with their
  consistency checks (loop closure, split-half). Constant-speed angles are experiment-only.
- Intrinsics are calibrated for the exact video mode (resolution, fps, lens, zoom) and image size used.
  Don't assume pixel alignment between any two image sources.
- ICP/refinement only for small residual correction; large corrections => flag scan unreliable.
- Every measurement carries: value, units, definition version, algorithm version, status, quality checks,
  scale uncertainty, and source method (e.g. `visual_hull`, `mvs_tsdf`).
- Every scan gets quality checks: frame count, angular coverage, pose-graph/loop-closure residuals,
  scale residual (known-size reference), segmentation consistency, start/end (0°/360°) consistency for subject
  motion, mesh holes/components, outliers. Reject or flag poor scans.
- Log every transform, filter and parameter affecting measurements (`run_log.json`).
- No accuracy claims from other sensors' papers; validate on our iPad, platform and protocol. Report MAE,
  bias, Bland-Altman, repeatability, not correlation alone.
- Clothed surface != skin surface; record clothing/posture metadata. Loose clothing caps torso status at
  `estimated` and blocks shape findings.
- A finding is shown only when every input passed its gates and the rule's evidence and our measured error /
  smallest detectable change allow it (see the plan). Rules are versioned data with cited sources.
- Body videos and meshes are sensitive personal data: pseudonymous IDs only, faces are identifiable, strip
  location metadata from derived copies, local storage, access control, retention policy, consent. Never
  commit scan data.

## Result status

- `measured`: derived directly from observed geometry that passed quality checks.
- `estimated`: depends on filled, carved-over (concavity) or model-assisted geometry, or a defined correction.
- `unreliable`: quality checks failed; value may be shown for diagnosis only, never as a result.
- `unavailable`: cannot be computed; no number is invented.

## Capture protocol (Stray Scanner, self-rotation)

- Rigid fixed mount, portrait; camera height and distance fixed and documented; as close as the full body fits
  (the recording check reports mm per depth pixel).
- Per session: an empty-scene recording from the same mount, then the subject recording; do not touch the iPad
  between them. A known-size reference (rigid bar or box) visible in the subject recording.
- Even lighting, plain static background, nothing else moving.
- Subject: close-fitting clothing, arms held 20-30 degrees away from the torso and still, feet hip-width apart
  (thighs must not touch), neutral head, no talking; one slow steady turn in 30-45 s. Three repeat turns for
  repeatability studies. Record deviations.

## Measurements

- Body frame: floor plane z = 0, +Z up along gravity (IMU), origin at the subject's rotation centre.
- Torso circumferences: horizontal slices at small intervals, closed-contour perimeter, explicit handling of
  multiple contours, anatomical region constraints (no global max/min), store the full
  circumference-vs-height profile. No convex-hull shortcut without justification (it bridges concavities).
- Limb circumferences: slice perpendicular to limb axes at defined landmarks; lower confidence until validated.
- Height: from a detected platform plane to head top; not raw mesh extent.
- Volume: only for sufficiently complete meshes with documented closure; else `unavailable`/`estimated`.
- Candidates: height; chest, waist, abdomen, hip; upper arm, thigh, calf (L/R); volume (if quality permits);
  circumference profile; shape comparison over time.
- Derived shape indices (WHtR, WHR, BRI; ABSI and BMI only with a device weight) inherit the weakest status of
  their inputs.
- Posture (shoulder level, trunk lean/shift, head-forward offset, back-surface asymmetry) and L/R symmetry are
  surface observations: never reported as spinal or clinical angles.
- Definitions are versioned in [docs/measurement_definitions.md](docs/measurement_definitions.md).

## Validation (mandatory before accuracy claims)

1. **Camera + scale**: calibration-board reprojection error; scale error on known lengths at scan distance.
2. **Pose tracking + reconstruction**: known objects (cylinder, box, sphere) turned at scanning distance;
   turn-angle accuracy, dimension error, seams/double surfaces.
3. **Mannequin** with known dimensions: full capture -> web upload -> result, repeated.
4. **Human pilot** (5-10 people, >=3 repeat scans with repositioning) vs. standardized tape and, if available,
   a reference scanner.

Metrics: MAE, bias, relative error, Bland-Altman limits, within/between-session repeatability, ICC, smallest
detectable change; geometry: point-to-surface/RMS deviation, completeness. Provisional targets (evaluation
targets, not claims): stable reconstruction with no large systematic distortion; early pilot circumference
error ~2 cm or 3-5%; repeatability materially better than the smallest change the product will report.

## Risks

| Risk | Mitigation |
|---|---|
| LiDAR scale/bias unvalidated; RGB has none | Known-size reference in every capture; scale residual per scan |
| Visual-hull concavity bias | Flag affected measurements; MVS benchmark; quantify on synthetic + objects |
| Subject sway/breathing during continuous rotation | Short steady turn, 0°/360° consistency check, reject |
| Motion blur, rolling shutter, compression | Lighting, slow rotation, sharpness-based frame selection |
| Camera-app processing (AF/AE, stabilization, HDR, VFR) | Locked settings, per-mode calibration, VFR detection |
| Self-rotation drift, arm/leg movement | Pose graph + loop closure, free-space culling, recording check |
| Findings read as diagnosis | Wellness wording, cited thresholds, validation gates, regulatory review |
| Segmentation errors (shadows, feet/platform) | Background plate, consistency checks, mask review in UI |
| Occlusion (armpits, inner thighs) | Standard pose, completeness reporting, no silent filling |
| Clothing, template bias, wrong slice level | Recorded metadata, geometry baseline, versioned definitions |
| False longitudinal change | Repeatability study, calibration lineage, minimum detectable change |
| Privacy of uploaded video | Local deployment, pseudonyms, metadata stripping, access control, retention |

## Phases

- **0-3 (done)**: synthetic foundation, dataset contract, web upload/job/viewer, Stray adapter, tracked RGB-D
  pipeline, refined mesh gate, template avatar, recording check, readings store.
- **M0-M8** (current): see [docs/poc_plan_digital_human_health.md](docs/poc_plan_digital_human_health.md):
  protocol + scale reference, object/mannequin validation, digital human v2 (Anny evaluation, pose normalisation,
  landmarks), shape/posture/symmetry features, findings engine, subject history and trends, human pilot (SDC per
  feature), BMI/BCM integration.

Future-proofing: new capture methods = new input adapters producing the same session dataset; depth = the
existing TSDF path behind an adapter; longitudinal = pseudonymous subject IDs + versioned definitions +
calibration lineage, comparisons only between compatible versions.

## Before changing code

1. Audit first; report actual structure, runtime, dependencies. Separate implemented vs. proposed.
2. Don't assume calibration, reconstruction, web or measurement code exists until checked.
3. Don't rewrite working components without auditing them; preserve existing tests and the TSDF path.
4. Small testable steps; get approval before changing architecture, data formats (schema versions) or stack.

## Implementation guidance

- Raw and processed artifacts separate: `scan_<session_id>/{session.json, source/, calibration/, frames/,
  processing/<run_id>/}`. Schemas in `schemas/` are normative.
- Unit tests use synthetic shapes with known dimensions (cylinders, spheres, boxes), rendered as both depth
  and RGB/silhouette views.
- Diagnostics and failure flags over silent guessing.
- Windows dev machine, Python 3.11, venv at `backend/.venv` (see README).

## Research leads (attribute numbers to their own setups; never predict our accuracy from them)

- Laurentini, "The visual hull concept for silhouette-based image understanding", IEEE TPAMI 1994.
- COLMAP (SfM/MVS): https://colmap.github.io/ ; OpenCV ArUco/ChArUco calibration: https://docs.opencv.org/
- Open3D (TSDF, point clouds): https://www.open3d.org/
- Anthropometric clothing measurements from 3D body scans: https://doi.org/10.1007/s00138-019-01054-4
- CALVIS (chest/waist/pelvis circumference on meshes): https://arxiv.org/abs/2003.00834
- Model-based anthropometry under clothing, low-cost depth: https://www.mdpi.com/1424-8220/24/5/1350
- Focused Human Body Model (CVPR 2025): https://mlanthology.org/cvpr/2025/chen2025cvpr-focused/
- Future depth path only: Apple ARKit ARDepthData https://developer.apple.com/documentation/arkit/ardepthdata ;
  iPad Pro LiDAR indoor-mapping evaluation (static vs dynamic) https://scholar.nycu.edu.tw/en/publications/evaluating-the-accuracy-and-quality-of-an-ipad-pros-built-in-lida/

## Skills (in .claude/skills)

- `scan-dataset-check`: validate a scan session folder.
- `measurement-review`: review measurement/reconstruction code against the rules above.
- `validation-report`: produce an accuracy/repeatability report from results.

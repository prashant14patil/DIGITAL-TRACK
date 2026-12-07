> **LEGACY (2026-12-07).** Kept for reference only; the project now follows [docs/plan/technical_plan.md](plan/technical_plan.md) and [docs/plan/stack_research.md](plan/stack_research.md). See [CLAUDE.md](../CLAUDE.md).

# Architecture

Direction and rules: [`CLAUDE.md`](../CLAUDE.md). This page tracks what exists.

```text
Stray Scanner export (.zip or unpacked folder)   [web upload -> API -> worker, or CLI]
        │
        ▼
 input adapters
   stray_rgbd  (PRIMARY: rgbd/stray.py; depth + confidence + odometry + IMU)   implemented, run on real exports
   video_rgb   (secondary: Camera-app video, turntable / silhouette carving)  ingest implemented; RGB recon experimental
   synthetic   (virtual turntable depth, synthetic Stray scenes)              implemented
        │
        ▼
 stray_rgbd: IMU vertical + floor ─► subject masks (depth vs empty scene, RGB-sharpened)
           ─► body-feature pose graph (rgbd/track.py) ─► two-pass TSDF + free-space culling (rgbd/tracked.py)
           ─► mesh QC / refined-mesh gate ─► measurement ─► surface confidence + quality report
 video_rgb: calibration (intrinsics; turntable angle/axis/scale) ─► visual_hull (experimental)
           mvs (COLMAP/OpenMVS, optional benchmark)                                    [later]
        │
        ▼
 processing/<run_id>/ {run_log, quality_report, measurements, meshes}
```

The primary workflow must run on CPU only (no NVIDIA GPU assumed). COLMAP dense MVS is an optional benchmark.

## Web layer (approved stack; upload, jobs, viewer and avatar work locally; SQLite and auth not built)

| Part | Responsibility |
|---|---|
| Frontend (React + Vite + three.js) | Upload video + session metadata, job status per stage, 3D viewer of a display-only mesh coloured by result status, measurement table, quality report, downloads. Never computes measurements. |
| API (FastAPI) | Create sessions, accept uploads, enqueue jobs, serve status/results/display assets. Thin: calls `digitaltrack`. |
| Worker | Runs the pipeline outside the request cycle. |
| SQLite | Sessions, jobs, result index. Raw/derived files stay in `scan_<id>/`. |

## Implementation status

| Package | Status |
|---|---|
| `dataset` (schemas, writer, loader, validate) | implemented, tested (v0.1.0 depth sessions) |
| `synthetic` (shapes, virtual turntable depth renderer, truth evaluation) | implemented, tested |
| `geometry` (transforms, depth→points) | implemented, tested |
| `reconstruction.tsdf` | implemented, tested against analytic truth (depth branch) |
| `quality.basic`, `quality.registration` | implemented; blind to line-of-sight calibration error (xfail test) |
| `measurement.basic` | provisional horizontal-slice perimeter only |
| `rgbd.textured` (`dt reconstruct-stray`) | texture-guided Stray Scanner RGB-D pipeline with GLB/PLY/OBJ export, quality report and RGB-only comparison; CLI only, not wired into the web app; tested on synthetic data and run on one real recording, **accuracy not validated**. See [rgbd_textured_pipeline.md](rgbd_textured_pipeline.md) |
| `ingest` (capture metadata, Camera-app video probe + lossless frame extraction -> `video_rgb` session, ingest from a finalized upload) | implemented, tested on synthetic videos. **Stray Scanner zip adapter** (`rgbd/stray.py`) written from the app's published format (depth PNG mm, confidence 0-2, `odometry.csv` intrinsics scaled from `rgb.mp4` size); every assumption is checked at load time; tested on synthetic data written in that format and run on the real exports listed below (frame sync, depth units, intrinsics scaling, IMU vertical checked there). See [ingest_and_calibration.md](ingest_and_calibration.md) |
| `calibration` (chessboard intrinsics -> `camera_calibration.json`; scale from known lengths; floor-plane fit) | implemented, tested on synthetic data; scale and floor results not persisted (no schema field). No ChArUco, no pose/angle estimation. See [ingest_and_calibration.md](ingest_and_calibration.md) |
| segmentation (Stray path) | `rgbd/segment.py` (depth vs empty scene) + `rgbd/rgbmask.py` (RGB sharpening); implemented, run on real exports |
| visual hull, synthetic RGB (secondary RGB path) | experimental only (`experimental/rgb_visual_hull.py`) |
| `longitudinal`, `reporting`, `experimental` | empty placeholders |
| `experimental` (RGB visual-hull demo; `body_regions` head/trunk/arms/legs split) | experimental, all output `unreliable`/`provisional`, display only. Region split is a height/width heuristic (crotch falls back to a fixed 0.47 when legs touch); never used for measurement. `scan_review` adds recording warnings (untested thresholds) and rough slice lengths as % of body height (`unreliable`, `unavailable` when the outline has a gap). |
| web frontend / API / job runner | upload -> ingest -> visual-hull mesh job -> viewer works end to end (experimental, non-metric). **Stray Scanner .zip** -> unpacked derived copy (`<upload>/extracted/`, zip untouched) -> `rgbd` self-rotation TSDF job (optional empty-scene upload as background; without one, a 0.75 m subject ROI around the image centre; if no pauses are found, 48 evenly spaced frames) -> metric mesh in the viewer, labelled not validated, no measurements. **Body avatar** page: own scan mesh (display copy cleaned shape-preservingly by `experimental/display_mesh.py`: floor spill, loose debris, Taubin smoothing, decimation; deviation from the source checked, falls back to the untouched mesh if RMS > 2 mm or P95 > 4 mm; no hole filling) coloured per region, with **DEMO** body-composition readings (`frontend/src/demoData.js`); no real BCM values, no standard ranges, nothing derived from geometry. Auth, SQLite, longitudinal history not built |

## RGB-D tracked pipeline (primary; `rgbd/tracked.py`, CLI `dt reconstruct-stray-tracked`), first real export 2026-11-26

Input: an unpacked Stray Scanner recording of the subject turning in front of a fixed iPad + an empty-scene
recording from the same rig (the CLI takes unpacked folders, not zips). The web job runs it when an empty scene
is uploaded (`api/jobs.py`). A parallel texture-guided pipeline exists in
`rgbd/textured/` (`dt reconstruct-stray`, no empty scene needed). Findings on the real export that shaped it:

| Finding (measured) | Consequence |
|---|---|
| iPad static: ARKit odometry moved 1.5 cm / 0.24 deg in 112 s | odometry/IMU give no subject pose; poses come from the body |
| rgb.mp4 HEVC CFR 60 fps, 6707 packets = 6707 odometry rows = 6707 depth PNGs | frame index = sync; OpenCV cannot seek, so RGB is decoded sequentially |
| depth 256x192 uint16 mm, confidence 0/1/2, depth outline matches RGB outline | depth is registered to RGB; intrinsics scaled 1920x1440 -> 256x192 |
| IMU accelerometer up agrees with the floor plane (1.5 deg) and the person's rotation axis (0.5-0.7 deg); up from the ARKit quaternion (`_up_camera`) is ~5 deg off | vertical = IMU gravity; ARKit-quaternion up only as a hint |
| shape-only registration (`rgbd.pose`) never closed the loop (48 deg) | RGB SIFT features lifted by confidence-2 depth, 4-DOF (yaw about vertical + xyz) RANSAC, multi-offset + loop-closure pose graph, convex Huber IRLS |
| Cauchy loss absorbed loop drift by breaking the chain at one weak view (22 deg jump) | Huber; outliers removed after the solve, never disconnecting a view |
| side views: texture is mostly the swinging arm -> yaw scatter ~+-5 deg | views with fast turns or contradicted poses are not fused; free-space vote with 5 cm margin |
| only subject pixels are fused, so moved arms/static strays leave ghosts | two-pass TSDF with free-space violation culling (removes geometry only; nothing filled or moved) |
| ARKit depth bleeds: the depth mask leaked onto the carpet around the feet and had a ~1 cm halo | depth mask sharpened with the RGB video vs the empty scene (`rgbd/rgbmask.py`): floor-colour veto below 25 cm, wall-match veto above 10 cm; only removes pixels (16 % on the first recording). Effect: 1 mesh component (was 4), floor residue trimmed after fusion 5k vertices (was 22k), split-half P95 4.2 mm (was 4.8), legs separated lower down; open inner-thigh surfaces now show as holes instead of a false bridge |
| arms hung against the torso in some views | the largest closed contour at waist/hip height includes the arms: perimeters are NOT anatomical |

Mesh finishing (2026-11-27):
* `reconstruction/mesh_qc.py`: `inspect_mesh` counts components, isolated vertices, degenerate / duplicated /
  self-intersecting triangles, non-manifold edges and vertices, holes, spikes; `repair_mesh` removes only faulty
  triangles and loose pieces (< 1 %), never moves a vertex or fills a hole. Applied to the measuring mesh
  (first real scan: 104 degenerate, 14 non-manifold vertices, 13 self-intersections -> 0; no floating pieces or spikes).
* `reconstruction/refine.py`: refined mesh = screened Poisson (depth 10) fitted to the measuring mesh, fill limited
  to 1 cm from data, gap-filled vertices flagged `estimated`, topology repaired. Gate: one component, manifold, no
  self-intersections, deviation RMS <= 2 mm / P95 <= 4 mm on the measured part, <= 15 % estimated, >= 95 % of the
  measured surface covered, and every measurement reproduced within max(5 mm, 0.5 %). `accepted` = measurement-
  eligible; otherwise `flagged`. Reported numbers always come from the measuring mesh. Depth 9 / 3 cm fill was
  rejected by the gate (domed unseen head top +24 mm; bridged the inner thighs).
* Web: the result page shows the refined mesh by default (satin, shadows, pale = estimated) with a toggle to the raw
  measuring mesh; the avatar uses the same refined mesh.

Body avatar (2026-11-27, user decision: template allowed, numbers only from the raw scan): `experimental/template_fit.py`
fits the CC0 MakeHuman base mesh (`experimental/assets/`) to the scan's display surface: height map to the scan's
landmarks, arms rotated in the frontal plane to the scan's arm angle, torso girth scaled by ONE factor from the scan's
chest circumference (user decision 2026-11-27: with loose clothing the waist/hip girth is the shirt's volume; mode
"profile" = girth at every height, for tight clothing). Base build: young male + 50 % max-muscle (CC0 MakeHuman
targets). No point-pulling: head, hands, feet and the waist/hip shape are template (head/hands/feet shown pale).
Torso deviation from the clothed scan is reported (first real scan: 28 mm RMS, mostly the shirt); refused only when
gross (> 50 mm RMS / 100 mm P95, or no person landmarks). Earlier attempts and why they were dropped: pulling every
template point to the scan (crumpled face, ring hands, kinked legs); girth profile from a loose shirt (bloated torso).

Recording check (quickcheck-0.2, `validation/capture_checks.py`): with the empty scene selected, the "Check
recording" button also reports resolution (mm per depth pixel), body in frame, thighs apart, arms away from the body,
arm stillness and turn duration, from ~40 sampled frames in about a second. On the first real recording it flags
exactly the causes found in the mesh: 10.3 mm/px at 2.2 m, thighs together, arms against the body, arms moving
(16-21 cm SD), 112 s turn.

Outputs: `refined_mesh.ply/.glb` + `refined_quality.json` (gate), `fused_mesh.ply/.obj/.glb` (metres, floor z = 0, +z up; GLB/OBJ carry display-only vertex colours),
`fused_points.ply`, `poses.json`, `quality_report.json`, `report.html` with previews, `run_log.json`. The report
includes a split-half check (interleaved halves fused separately). All measurements are `unreliable` until the
validation stages in CLAUDE.md are done on this rig.

## Detail and completeness audit (2026-12-02, pipeline `rgbd-tracked-0.2`)

Audit of the two real person recordings (11-25: 112 s, loose shirt; 12-01: 61 s, white shirt, jeans) against the
goal "preserve every recoverable contour". Measured causes, what changed, and what remains:

| Finding (measured) | Change | Result |
|---|---|---|
| 12-01: a 1.4 m hole on the front chest; no closed trunk outline from 1.00 to 1.30 m, so no chest value. The chest was seen with confidence-2 depth by 130 views, but only 47 % of those pixels were in the subject mask: the RGB **wall veto** removed shirt pixels whose colour matched the off-white wall, regardless of depth (1 of 518 fused views covered the patch) | `rgbd/rgbmask.py`: the wall veto acts only in a 2-depth-pixel band at the mask outline (where depth bleeds); inside the mask depth separates person and wall. Test with a wall-coloured shirt | holes 181 -> 142, open boundary 18.3 -> 15.8 m, chest hole gone, trunk slices with a closed outline 0 % -> 98 % in that band, chest / waist / hip computed. Split-half P95 unchanged (2.9 mm) |
| 12-01: legs one outline at every height (thighs together), so no crotch, so no waist/hip | `measurement/body.py` 0.5: two lobes with a pinch inside one outline; crotch chord through the pinch; flagged | crotch 0.64 m (flagged: 0.38 of height); thigh/calf stay `unavailable` (a merged outline gave 0.93 m "thigh" before the strict rule) |
| Residual blur between views: is it rigid pose error? | `rgbd/refine_poses.py`: bounded per-view point-to-plane ICP against the other views' raw points (gauge fixed, Tukey kernel, bounds 3 deg / 2 cm, rejected views keep the graph pose). v0.1 aligned to the TSDF mesh and inflated a synthetic box every round (outward TSDF bias); fixed in 0.2 | real 12-01 data: median correction 0.20 deg / 1.9 mm, split-half P95 2.95 -> 3.31 mm (worse), depth residual unchanged, perimeters +2..+10 mm. **Off by default** (`TrackedParams.pose_refine`): the pose graph is already at ~0.2 deg; the remaining scatter is non-rigid (breathing, clothing, arm motion) and sensor noise |
| No per-surface statement of what was actually seen | `quality/surface_confidence.py`: per-vertex support / agreement / hole-rim class (green observed, yellow low confidence, red unobserved or estimated), per-region completeness (head, trunk, arms, hands, legs, feet), multi-angle consistency (signed residual per viewing sector of 45 deg: front, sides, back and the 45 deg views), geometry `measurement_ready` verdict | `mesh_confidence.glb/.ply`, `surface_confidence.json/.png`, two quality checks; web: "Confidence map" toggle, region table, viewer presets front / back / left / right / 45 deg / top |
| Side-profile shape not reported | chest / waist / hip also carry the outline's lateral width and front-back depth | shown in the measurement table |

Limits that remain (sensor or capture, not software): the body is ~4,000 depth pixels per view (256x192 at ~2 m,
~10 mm per pixel), so fingers, and hands as a whole, are 1-2 pixels wide; forearms/hands are the largest holes
because the arms moved during the turn; foot soles (on the floor) and the head top (above the camera line of sight)
are never observed and stay open (no hole filling); touching thighs cannot be separated, so thigh/calf are
`unavailable` until the subject stands with thighs apart; loose clothing is measured as the clothing surface. No
accuracy is claimed: no known-size reference and no tape comparison exist for these recordings.

## Stray loader re-check (2026-12-03, adapter `stray_scanner_v1.1`)

Locked in by `tests/unit/test_stray_real_layout.py` (6 frames of a real empty-scene export, no person). Two real
mismatches fixed in `rgbd/stray.py`:

* **Hidden first RGB packet.** `rgb.mp4` starts with a packet at PTS -1/60 s hidden by an MP4 edit list; OpenCV
  decoded 952 of 953 (3642 of 3643) frames and its frame 0 was packet 1, so every RGB frame was paired with the
  previous depth frame. `iter_rgb_frames` now decodes with ffmpeg `-ignore_editlist 1`.
* **ARKit pose convention.** The odometry quaternion is camera-to-world for an OpenCV-axis camera; `_up_camera`
  applied an extra diag(1, -1, -1), which mirrored the camera tilt (5.1-11.6 deg off the IMU on all 8 exports).
  Without it: 0.07-0.16 deg from the IMU on the empty scenes. The tracked pipeline takes vertical from the IMU and
  was not affected by this one; the recording check, quickcheck and `rgbd/pipeline.py` were.

Open, not blocking: the floor plane fitted to the depth and the IMU vertical disagree by **1.5-1.95 deg** on every
recording measured so far (11-25 empty scene: 1.65 deg over 30 views, 1.95 deg on the 6-frame fixture; 1.5 deg
noted on 2026-11-26), while the tracked pipeline's own floor fit on the same empty scene gives 0.80 deg
(`vertical_agreement_deg`), so the size depends on the fit; the other exports are not measured yet. Cause unknown (floor-fit bias, e.g. depth bias with range, or a floor that is not level).

## Open3D note

The legacy `ScalableTSDFVolume` returned an **empty mesh for every input** (even a flat plane) in
Open3D 0.20.0 on Windows / Python 3.11. The pipeline uses the sparse tensor API
`open3d.t.geometry.VoxelBlockGrid` instead. The backend and version are recorded in every `run_log.json`.
`UniformTSDFVolume` also worked in a quick check but needs a dense cube, which is expensive at body scale.

## Known TSDF characteristic (synthetic)

On noise-free cylinders the fused circumference is biased **outward** (about +0.8% at 4 mm voxel / 20 mm
truncation), growing with truncation distance and reduced by rejecting grazing-angle (low-confidence)
samples. It is a property of projective TSDF at silhouettes, reproduced on a virtual sensor. Behaviour on real
depth data must be measured on real objects before any correction is considered.

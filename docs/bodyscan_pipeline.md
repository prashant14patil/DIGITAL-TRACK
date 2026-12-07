# Body scan pipeline, stages 2-8 (plan 2026-12-07)

Plan: [plan/technical_plan.md](plan/technical_plan.md) ("Our pipeline"). Code: `backend/src/digitaltrack/bodyscan/`.
CLI: `dt scan-fuse <unpacked Stray folder> [--empty-scene <folder>] [--out results/bodyscan]` (stages 2-5), then
`dt scan-fit <run folder>` (stages 6-7) and `dt scan-measure <fit folder>` (stage 7 again after a definition change).
Status: **built and run on two real recordings; geometry accuracy not validated** (no known-size reference yet).

## What each stage does

| Stage | Module | Method |
|---|---|---|
| 1 input | `rgbd/stray.py` (legacy, reused) | Stray Scanner depth (mm -> m), confidence, intrinsics scaled to depth, IMU gravity |
| 3 segmentation | `segment.py` | Floor: Open3D RANSAC plane within 35 deg of IMU gravity, least-squares refit, floor frame z up. Person: points 2 cm - 2.3 m above floor, DBSCAN above 10 cm, nearest cluster + clusters within 0.6 m, feet added back under the person. Optional empty-scene plate. Runs on every loaded frame (10 fps). |
| 2 keyframes | `keyframes.py` | Dense turn tracking over every frame: RGB SIFT features in the person mask lifted by confidence-2 depth (legacy `rgbd/track.py` functions), anchor every 5 deg; loop closure (late frames vs first 90 deg, most inliers); Open3D pose graph. Then 36 angular bins of 10 deg, best frame per bin (high-confidence depth share x RGB sharpness). |
| 4 clouds | `clouds.py` | Masked depth -> points in the floor frame, RGB colour, normals toward the camera. Saved as `keyframes/kf_NN.ply`. |
| 5 fusion | `fuse.py` | Consecutive keyframes start from the tracked relative pose; Open3D ICP (point-to-plane coarse, coloured ICP fine) may refine by at most 2 deg, else the texture pose is kept; skip edges k->k+2; loop edges last->first; Open3D pose-graph optimisation; merge, 5 mm voxel, statistical outlier removal. Saved as `fused.ply` and `fused_by_keyframe.ply` (diagnostic colours). |

Every run writes `run_log.json` (command, versions, input SHA-256, all parameters, every stage report, checks).

## Why it is built this way (measured 2026-12-07 on the 2026-12-01 recording)

- Keyframes evenly spaced in **time** left 36 deg gaps: people turn in stops and quick steps. Hence angle spacing.
- **Geometric and coloured ICP alone** between keyframes 10 deg apart gave random steps (0-37 deg) and a total turn
  of 279-336 deg on a turn that was 360 deg (frame 601 matched frame 0 directly within 1 deg, 115 RGB inliers).
  The body is close to a cylinder: ICP slides along it. Eroding the ICP target silhouette (0-5 px) did not help.
- **Dense RGB-feature tracking** chained to 370-421 deg (drift 10-60 deg); a loop closure against the start of the
  turn brings it to 356-360 deg. ICP on top of a texture match made drift worse (small slides add up), so the
  tracker uses texture poses as they are and ICP only where texture fails.

## Results on real recordings (scale not validated; numbers are pipeline self-checks, not accuracy)

| Recording | Turn after loop closure | Drift corrected | Loop edges | Max gap | Split-half median / P95 | Status |
|---|---|---|---|---|---|---|
| 2026-12-01 (`2544c93d82`), 2 runs | 355.1 / 355.6 deg | 23-38 deg | 9 | 20-25 deg | 5.3 / 16-17 mm | warn (pair fitness, split-half) |
| 2026-12-02 (`ba10116ca4`) | 358.1 deg | 60 deg | 9 | 19.8 deg | 6.6 / 23.5 mm | warn (doubled surfaces, step tilt 9 deg) |

Run folders: `results/bodyscan/<recording>/run_<UTC>/` (git-ignored).

## Known limits (open)

- **Sway and arm motion stay in the fused cloud** as doubled surfaces (split-half P95 16-24 mm). The plan assigns this
  to stage 6 (Anny fit with a per-frame pose); rigid fusion cannot remove it.
- **Tracking drift differs between runs** of the same recording (Open3D multithreaded ICP is not bit-reproducible and
  small differences change accept/reject decisions). The loop closure absorbs it; the corrected totals agree within
  0.5 deg on the 12-01 recording.
- **Drift is spread over the turn, not located**: on 12-02 (60 deg drift) the fused surface is visibly doubled.
- The ARKit-pose gravity fallback (`_up_camera`) is only used when `imu.csv` is missing or noisy.
- No known-size reference in these captures: the metric scale is the iPad's own and **unvalidated**.

## Stages 6-7: Anny fit and girths

| Stage | Module | Method |
|---|---|---|
| 6 body model fit | `fit.py` | Anny 0.6.2 (Apache-2.0, default topology; the non-commercial SMPL download is blocked in code). Own PyTorch optimiser: shared phenotypes, scale, heading, translation and base pose (arms, legs, spine, neck); 9 groups of consecutive keyframes each get their own arm-pose change and a small rigid sway correction. Loss: Huber point-to-plane (+ 0.2 point-to-point) scan->model. Four heading starts, keyframe 0 assumed facing the camera. |
| 7 girths | `measure.py` | Horizontal slices of the fitted mesh (trimesh, MIT; shapely BSD-3). Waist: height of Anny's own waist vertex loop. Hip: most posterior buttock vertex near the hip joints, moved up until one loop surrounds both legs. Chest: below the armpit (first slice under the shoulders with both arms separate), largest torso loop. Definitions `bodyscan-girths-0.2`. Each girth carries scan support at its height and quality flags. |

Outputs in `<run>/fit_<UTC>/`: `avatar.ply` (fitted body, metres), `fit_state.npz`, `fit_log.json`, `measurements.json`.

### Measured while building (2026-12-07)

- Synthetic Anny body (known shape, 24 partial views, 2 mm noise): fit 0.1 girths were ~2 cm small (priors as large as
  the data term); fit 0.2 (priors 1000x weaker, model->scan term off): waist / hip / chest within -4 to -7 mm.
  Locked in by `tests/unit/test_bodyscan_fit.py` (tolerance 10 mm).
- Girth definitions 0.1 took band maxima: the hip landed at the crotch and the chest at armpit height with the arms in
  the loop (chest 1.344 m on 12-01). 0.2 fixes both (checked on slice pictures).
- **Real recordings, sensitivity**: on 12-01 the waist moved 0.864 -> 0.916 m between fit 0.1 and 0.2. The scan band is
  ~2 cm thick from sway and clothing, so the fitted surface position inside it depends on the loss. Real girths are
  therefore not trustworthy before the tape comparison (plan next step).
- 12-02: doubled scan (split-half P95 23.5 mm) and an ambiguous heading: all girths flagged `not reliable`.
- **Pipeline repeatability, same recording** (12-01, two full stage 2-7 runs, fit 0.2): waist 0.916 / 0.918 m,
  hip 1.015 / 1.020 m, chest 0.963 / 0.954 m, fitted height 1.705 / 1.698 m. This is software run-to-run spread
  only, not a repeat-scan study. Both runs are flagged `not reliable` (split-half P95 15.8-16.7 mm, support
  residual 10.2-10.5 mm: just over the provisional limits).

### Quality flags (provisional thresholds, from two recordings)

`scale not validated` on every girth until a known-size reference is captured; `not reliable` when the scan has
doubled surfaces (split-half P95 > 15 mm), stage 5 failed, the heading is ambiguous (best two starts within 2 % in
loss) or the girth height has weak scan support (residual median > 10 mm).

## Stage 7 (continued): segment volumes and posture (`measure.py`, in `dt scan-measure` / `dt scan-fit`)

**Volumes** (`bodyscan-volumes-0.1`): the fitted Anny mesh, main skin shell only (the eye and mouth shells, about
60 mL, are dropped). Each vertex goes to the part (head, trunk, left/right arm, left/right leg) whose bones carry
the most skinning weight; each face takes its vertices' majority part. Each piece is closed by fanning every cut loop
to its centroid, so neighbouring caps cancel and the parts sum to the whole (`sum_check_ml`). Cuts follow the
skinning weights, not anatomical planes. Volume scales with the cube of the scan scale (1 % scale is about 3 %
volume). Geometry only: no density, fat or muscle is derived.

**Posture** (`bodyscan-posture-0.1`): from fitted joints in the floor frame. Fit 0.2 moves only spine03, neck01,
the hips and the arms; the pelvis, knees and collarbones stay at the model's rest pose. Reported therefore: shoulder
height difference, trunk side and forward lean (hip-joint midpoint to shoulder midpoint), head forward (cm and
angle) and head side tilt. Not measured, and said so in the output: pelvis tilt, knee alignment, whole-body lean,
spine curvature / scoliosis screening. Wellness screening wording only. On the unposed default Anny the side
indicators are 0 and the forward ones are 2.9 deg trunk lean / 1.0 cm head forward: the model's own rest posture is
in every absolute value, so compare visits of one person, not a value against a norm. Flags: the scan flags without
the scale flag (angles do not depend on scale; a heading swap flips the signs).

Measured 2026-12-07 (`dt scan-measure` on the saved fits):

| fit | total volume | trunk / legs L, R | head fwd angle | head side tilt | trunk fwd lean |
|---|---|---|---|---|---|
| 12-01 fit 0.1 (`110326Z/111117Z`) | 64.66 L | 32.74 / 10.95, 10.93 L | 1.1 deg | 1.6 deg | 2.7 deg |
| 12-01 fit 0.2 run 1 (`110326Z/112235Z`) | 70.04 L | 36.24 / 11.37, 11.33 L | 4.6 deg | 6.3 deg | 5.4 deg |
| 12-01 fit 0.2 run 2 (`113211Z/113628Z`) | 69.59 L | 36.09 / 11.31, 11.22 L | 8.7 deg | 7.8 deg | 6.1 deg |
| 12-02 fit 0.2 (`104446Z/112723Z`) | 91.04 L | 44.49 / 16.06, 15.92 L | 7.0 deg | 9.8 deg | 4.7 deg |

- Volumes repeat within 0.45 L (0.6 %) between the two fit-0.2 runs of the same recording. Scale is not validated.
- Posture does **not** repeat yet: head forward angle 4.6 vs 8.7 deg on the same recording, and fit 0.1 (stronger
  priors) left the neck near rest. The neck angle follows fit settings and scan noise around the head more than the
  person. Do not show posture as a result before a repeat-capture check; keypoints (Apple Vision, plan) and free
  pelvis/knee joints are the candidates to make it measurable.
- 12-02: the doubled scan (fitted height 1.97 m) inflates every volume; flagged `not reliable`.

## Stage 8: scan + Tanita BCM report (`report.py`, `dt scan-report`)

```
dt scan-report <run>/fit_<UTC> --bcm export.csv --bcm-date 2026-12-01 --scan-date 2026-12-01 --subject S001
```

Writes `report.json` and a self-contained `report.html` (default `<fit>/report_<UTC>/`):
- **Body composition (Tanita BCM)**: one reading, exactly as exported (weight, body fat %, muscle mass, segmental fat
  if present). Nothing is computed from it. The BCM file's SHA-256 is logged.
- **Fitted body**: front and side silhouettes of the fitted Anny mesh, with lines at the girth heights.
- **Girths**: value in cm, reliability and every flag from stage 7. Fitted-model height, marked as not a
  stadiometer height.
- **About these numbers**: composition only from the BCM, the scan never measures fat or muscle; the published iPad
  LiDAR limits of agreement (about +/-3 cm) with no better accuracy claimed; wellness, not diagnosis.

BCM input: the real Tanita export format is still unknown (plan next step: ask Tanita). Until then the report takes a
CSV/TSV through the legacy tolerant importer (`api/readings_import.py`, columns matched by name) or one reading as
JSON. With several readings in the file, `--bcm-date` must pick one; the tool never guesses. With `--scan-date` it
records the days between scan and BCM reading and warns when they are not the same day.

The report also shows the segment volumes and the posture indicators with their flags, the "not measured" list and
the wellness wording.

Checked 2026-12-07 on the real 12-01 fit (`run_20261207T113211Z/fit_20261207T113628Z`) with a TEST BCM CSV (made-up
values, not a real export): waist 91.8, hip 102.0, chest 95.3 cm, all `not reliable`; the two-reading file was
refused without `--bcm-date`; silhouettes checked by eye.

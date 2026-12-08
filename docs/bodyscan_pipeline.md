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
- (Fit 0.2; superseded by fit 0.4 below.) Posture does **not** repeat yet: head forward angle 4.6 vs 8.7 deg on the same recording, and fit 0.1 (stronger
  priors) left the neck near rest. The neck angle follows fit settings and scan noise around the head more than the
  person. Do not show posture as a result before a repeat-capture check; keypoints (Apple Vision, plan) and free
  pelvis/knee joints are the candidates to make it measurable.
- 12-02: the doubled scan (fitted height 1.97 m) inflates every volume; flagged `not reliable`.

### Posture 0.2 with fit 0.3 / 0.4 (2026-12-08)

The fit 0.2 posture did not repeat, and pelvis and knees could not be measured. Changes:
- **Fit 0.3**: the pelvis (`root`), both collarbones and both knees (`lowerleg01`) also get a shared fitted rotation.
  Each fit saves a rest skeleton (same shape and scale, zero pose) in `fit_state.npz` (`bone_heads_rest`).
- **Posture 0.2**: new indicators pelvis side tilt, pelvis forward tilt (root to spine04, against the rest skeleton)
  and a frontal knee angle per leg (positive = knee outward). Every indicator carries `rest` and
  `change_from_rest`. An indicator is reported only if its joints were free in the fit (older fits: pelvis and
  knees listed as not measured).
- **Fit 0.3 failed on real data**: the left leg twisted 55 deg at the hip and 85 deg at the knee, cancelling out. A
  twist about a bone's own long axis hardly changes the outline, so the scan does not constrain it (picture
  checked: kinked knee).
- **Fit 0.4**: twist about each bone's long axis is penalised (`w_twist_prior` 1e-2; the root is exempt). The axis
  is found per bone by probing the rest body (the rotation that moves the joints below least). Legs straight again
  (checked on the picture), hip 3-15 deg, knee 1-2 deg.

Synthetic check (`test_fit_recovers_known_posture`): a body posed at the pelvis, a collarbone, a knee, spine03 and
the neck. Change-from-rest recovered within 0.7 deg and 0.3 cm (e.g. pelvis side tilt -3.4 true / -3.0 fit, head
side tilt -8.6 / -9.1). Girths within 6 mm.

Real, 12-01, two stage 2-5 runs, each refitted with fit 0.4 (`110326Z/fit_20261208T075954Z`,
`113211Z/fit_20261208T080429Z`):

| quantity | run 1 | run 2 |
|---|---|---|
| waist / hip / chest (m) | 0.914 / 1.014 / 0.977 | 0.920 / 1.018 / 0.963 |
| total volume (L) | 70.46 | 69.82 |
| shoulder height diff (cm) | 0.7 | 0.3 |
| trunk side / forward lean (deg) | -0.1 / 0.8 | -1.2 / 0.8 |
| head forward angle / side tilt (deg) | -0.7 / 4.5 | 1.0 / 4.6 |
| pelvis side / forward tilt (deg) | -3.6 / -1.9 | -4.6 / -2.2 |
| knee left / right (deg) | 0.1 / -0.7 | -0.1 / -0.2 |

(posture values are change from rest)

- Largest run-to-run difference: 1.7 deg (head forward angle). Fit 0.2 differed by 4.1 deg.
- This is software repeatability on one recording, not a repeat capture. Whether e.g. the -4 deg pelvis side tilt is
  real (weight on one leg?) is unknown until the repeat-scan session.
- The heading remains ambiguous on this recording (posture flagged `not reliable`), and a front/back swap flips
  every sign.

### Heading from faces (fit 0.5) and floor contact (fit 0.6), 2026-12-08

**Heading** (`facing.py`): the RGB frame of each keyframe is decoded again from the recording (read only) and
turned upright using IMU gravity. An OpenCV Haar frontal-face cascade (bundled with opencv-python, Intel
open-source licence, BSD-style) runs on the upper half. The front is the circular mean of the camera directions
of the keyframes with a face. Only frontal detections are used: the profile cascade fired on back views.
- The fit takes the lowest-loss heading start whose front is within 60 deg of the face direction. If none is,
  the scan is flagged.
- Real data: 7-8 of 35 keyframes with a face on every run. Fitted front 8-11 deg from the face direction.
- The old "heading ambiguous" flag was wrong: starts 0 and 3 converge to the same front (within 13 deg of the
  faces), so their near-equal losses were one answer found twice. The starts facing away cost 30-37 % more.
  `_heading_tie` now compares only starts whose fronts differ by more than 60 deg.

**Floor contact** (fit 0.6): the lowest point of each posed body is pulled to the stage-5 floor (z = 0) with
weight 10 on (lowest z)^2. A hard minimum, because a soft-min sits about 2 cm low under many foot vertices.
- Without it, fit 0.2-0.5 on 12-02 put the feet 16-27 cm below the floor: fitted height 1.97-2.03 m for a scan
  about 1.75 m tall, volume 91-101 L. The scan did contain the feet (0.5th height percentile 9 mm).

Fit 0.6 on the real runs (posture = change from rest, deg):

| run | waist / hip / chest (m) | fitted height | volume | pelvis side / fwd | head fwd angle | flags left |
|---|---|---|---|---|---|---|
| 12-01 `110326Z/fit_20261208T085433Z` | 0.911 / 1.022 / 0.963 | 1.695 m | 69.32 L | -1.9 / -1.4 | -2.1 | doubled surfaces (16.7 mm) |
| 12-01 `113211Z/fit_20261208T085921Z` | 0.921 / 1.028 / 0.961 | 1.695 m | 69.83 L | -2.9 / -1.0 | 0.2 | doubled surfaces (15.75 mm) |
| 12-02 `104446Z/fit_20261208T084948Z` | 0.895 / 1.029 / 0.960 | 1.720 m | 71.09 L | 0.9 / 2.6 | 9.5 | doubled surfaces (23.5 mm), weak waist support |

- 12-01 run to run: girths within 1.0 cm, volume 0.5 L, posture within 2.3 deg (head forward angle).
- 12-01 scan top about 1.70 m, fitted 1.695 m. 12-02 scan top about 1.75 m, fitted 1.72 m.
- 12-02 vs 12-01 (if the same person): girths within 2.6 cm. Posture differs more (head forward angle 9.5 vs about
  0 deg). 12-02 is the doubled scan.
- Still software and recording checks only: no tape, no repeat capture.

### Where the remaining 10 mm residual comes from (2026-12-08)

- **Not depth noise**: single-keyframe points lie about 1 mm from their own local plane (median, both recordings).
- **Mostly not sway**: on 12-01 run 2, more per-group corrections lower the scan-to-body median only a little.

  | groups | residual median | runtime | girths vs 9 groups | posture vs 9 groups |
  |---|---|---|---|---|
  | 9 | 9.95 mm | default | – | – |
  | 18 | 9.14 mm | 185 s | within 4 mm | within 0.5 deg |
  | 35 (one per keyframe) | 8.59 mm | 338 s | within 8 mm | within 0.5 deg |

  `groups=9` stays the default.
- **Mostly shape the model cannot follow**, by height band:

  | band | 12-01 median | 12-02 median | note |
  |---|---|---|---|
  | 0-0.5 m | 9-14 mm | 14-20 mm | 90th percentile 3-6 cm: sneakers and jeans; Anny has bare feet |
  | torso | 7-8 mm | 10-13 mm | |
  | head, 1.6-1.8 m | 8 mm | 23-28 mm | |

  A shoe sole also defeats the floor-contact term: the model's sole goes on the floor, the real foot stands
  higher. 12-02: fitted top 2.7 cm below the scan top.
- **Protocol updated**: barefoot, shorts or leggings. The stage-5 "doubled surfaces" flag (split-half P95) measures
  the fused cloud, not the fit. Whether it should still gate girths is a question for the tape comparison.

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

## Validation tool (`validate.py`, `dt scan-validate`)

Reads a tape sheet (CSV, one row per scan; protocol and template in
[capture_and_tape_protocol.md](capture_and_tape_protocol.md)), reads each fit's `measurements.json` and reports:
- accuracy per girth and fitted height vs stadiometer, using the legacy `validation/stats.py` unchanged (bias, SD,
  Bland-Altman limits, MAE); on all scans and on `ok` girths only;
- repeatability (within-subject SD, SDC95) of girths, volumes and posture over repeat scans.

Self-check 2026-12-08 on the two fit-0.2 runs of the 12-01 recording, entered as two "scans" of one subject. This is
software spread only, not a repeat capture.
- Girths Sw: waist 1.3 mm, hip 3.7 mm, chest 7.0 mm.
- Total volume Sw: 0.32 L.
- Head forward angle Sw: 2.9 deg (SDC95 8.0 deg). Posture stays unusable until it improves.

## Determinism (2026-12-08)

Found by running the web scan job on a recording that had already been processed with the CLI. The two uploads
held the same bytes (identical SHA-256 of `rgb.mp4`, `odometry.csv`, `imu.csv`), and the parameters were the same,
but the results differed:

| | CLI run (2026-12-07) | web run (2026-12-08) |
|---|---|---|
| waist / hip / chest | 89.5 / 102.9 / 96.0 cm | 89.4 / 102.7 / 98.3 cm |
| fitted height | 172.0 cm | 173.1 cm |
| volume | 71.09 L | 72.84 L |

**Cause:** the floor RANSAC. Open3D 0.20 `segment_plane` runs in parallel threads, so `o3d.utility.random.seed` does
not make it repeatable. On this recording the first plane had 29813 vs 29873 inliers, and the floor normal moved by
0.04°. That small change altered which frames the stage-2 turn tracking accepted (failed frames
[349, 350, 360, 482] vs [175, 176, 187, 349, 350, 482]) and which loop edges it found, and everything downstream.

**Fix:** `segment.plane_ransac`, a seeded numpy RANSAC that gives the same plane on the same input.

**Check (same recording, two runs):**
- stages 2-5: identical `run_log.json`;
- stages 6-7: girths within 0.4 mm, volume within 0.02 L, posture within 0.1°. The rest is PyTorch CPU
  floating-point order.
- After the fix this recording gives waist / hip / chest 89.3 / 102.4 / 97.8 cm, height 173.3 cm and 72.3 L.

**What it means:**
- Reprocessing a recording now reproduces its numbers.
- The pipeline is very sensitive to small upstream changes: a 0.04° floor change moved chest girth by 2.3 cm. A
  repeat *capture* tests this sensitivity. It is still needed, and reprocessing is not a substitute.
- Results made before 2026-12-08 are one draw each. The repeatability figures quoted earlier compared runs that
  could differ for this reason alone.

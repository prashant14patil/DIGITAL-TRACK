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

## Processing spread and fit 0.7 (2026-12-08)

**Method:** one recording (`ba10116ca4`) processed repeatedly. Each run changes only the floor-RANSAC seed: the floor
tilt moves by about 0.02°, a change that is equally valid every time. The spread of the results is the uncertainty
the processing adds on its own, before any capture-to-capture difference.

**What varies:** the floor change alters which 36 of the 610 frames become keyframes. Other seeds share only 3 to
20 keyframes with seed 0. The person sways and moves their arms during the turn, so each keyframe set gives a
slightly different body cloud.

**Why the girths spread:** the fit treated every scan point as body surface, with a Huber loss that is linear
beyond 1 cm. Stray points (doubled surfaces, background) therefore pulled the surface outwards with constant force.
A messier cloud gave a larger body: the run with the highest residual had waist 100 cm and 89 L.

**Synthetic check:** a known Anny body, with a doubled surface (1 to 3 cm outward on 40 % of half the views) and 3 %
stray points. The fit-0.6 errors were waist +17 mm, chest +15 mm and volume +2.5 L.

Same 7 stage-5 runs (5 with 36 keyframes, 2 with 72), fit only:

| fit | waist SD | hip SD | chest SD | volume SD | clean synthetic within 10 mm |
|---|---|---|---|---|---|
| 0.6 (no trimming) | 3.9 cm | 4.0 cm | 2.7 cm | 6.1 L | yes |
| trimming at 3 cm from the start | 2.0 | 2.0 | 1.4 | 2.5 L | **no** (chest -14 mm) |
| trimming at 3 cm from 40 % of iterations | 4.1 | 4.1 | 2.5 | 5.5 L | yes |
| trimming at 3 cm from 15 % | 3.0 | 2.7 | 2.0 | 3.4 L | yes |
| **0.7: trim distance 10 cm shrinking to 3 cm by 40 %** | **2.9** | **2.6** | **1.8** | **3.1 L** | yes |

Other findings from these runs:
- **More keyframes did not help.** With 72 keyframes, 4 runs under fit 0.6 gave waist SD 4.5 cm and volume SD 7.3 L,
  although the doubled-surface P95 fell from 22 to 15 mm.
- **1 run in 6 (36 keyframes) failed stage 5.** Stage-2 tracking over-counted the turn (445°), and no loop closure
  was accepted (closure errors about 60°). The run was rejected with a failed check, not reported with wrong
  numbers.
- **The processing spread (girth SD 2-3 cm) is as large as the published ±3 cm limits of agreement.** Until it is
  reduced, one scan's girths are indicative only.

Next options, in order of cost:
1. Process each scan 3 to 5 times with different keyframe sets, and report the median plus the spread.
2. Absorb the sway in the fit, as the plan describes: shape shared across frames, small per-frame pose.

## Median of K processing runs (`ensemble.py`, `dt scan-run`, web default), 2026-12-09

**What it does:** each scan is processed K times (default 3, in parallel processes). Member j shifts the stage-2
angle bins by j/K of a bin (`KeyframeParams.bin_phase`), which gives a different, equally valid keyframe set
deterministically, with no random seeds.

**What is reported:**
- every girth, volume, the fitted height and every posture indicator is the median over the members, with min,
  max and range;
- a range above the provisional `SPREAD_LIMITS` (girth 2 cm, volume 2 L, height 1.5 cm, posture 3° / 1.5 cm)
  adds a flag and marks the value not reliable;
- the body shown is the member closest to the medians;
- `ensemble.json` sits in that member's fit folder, and the other members get `ensemble_member.json` (hidden in the
  web list);
- `reported_measurements()` is the one reader used by the API, the report and `dt scan-validate`.

First real run (`ba10116ca4`, K=3, fit 0.7, 391 s wall on the dev laptop, all 3 members passed stage 5):

| | median | range |
|---|---|---|
| waist | 91.0 cm | 2.3 cm (flagged) |
| hip | 103.5 cm | 1.9 cm |
| chest | 99.1 cm | 0.5 cm |
| volume | 73.6 L | 2.9 L (flagged) |
| fitted height | 172.6 cm | 1.0 cm |

The range is a processing uncertainty only. Capture-to-capture and tape agreement are still unmeasured.

## Stage-2 loop closure with large drift (2026-12-09)

**Failure:** 1 of 6 processing runs of `ba10116ca4` failed stage 5 (no loop closure). Chained turn tracking had
drifted 85°. The 15 loop edges measured the drift consistently (closure errors -75° to -98°), but Open3D's line
process pruned every one of them as an outlier ("uncertain" edges). The turn was therefore read as 445°, so the
keyframe bins did not end back at the start.

Runs with 23° and 60° drift kept all 15 edges.

**Fix (`keyframes.coarse_turn_angles`):** if every uncertain loop edge is pruned and the loops agree with each other
(closure errors within `loop_agree_deg` = 30°), the pose graph is re-optimised with them as certain edges. The run
log records `loop_mode`.

**Check:**
- the failed run now passes: turn 359.8°, waist / hip / chest 91.6 / 103.3 / 97.8 cm;
- a run where the fallback does not trigger gives identical stages 2-5.

**Limit:** loops that disagree (possible false matches) are still not trusted, and such a scan still fails stage 5.

## A-pose check (`measure.pose_check`, 2026-12-09)

The protocol needs an A-pose, and a scan out of A-pose is not as accurate. Stage 7 now measures the pose of the
fitted body and marks only the measurements each pose error affects as not reliable (`measurements.json`
`pose_check`; flags start with `pose:`). Definitions `bodyscan-apose-0.1`; limits PROVISIONAL (capture protocol, not
yet tied to measured girth error):

| check | how | limit | affects |
|---|---|---|---|
| arm out from the body | upper arm (shoulder to elbow joint) from vertical, frontal plane | 20-50 deg | < 20: chest, waist, volumes; > 50: chest |
| arm forward / back | same, sagittal plane | within +-20 deg | chest, waist, hip (arm hides the torso from some views) |
| left/right difference | difference of the two arm angles | <= 15 deg | posture (shoulder height, trunk lean) |
| arm gap to the body | fitted arm vertices within +-3 cm of the waist / hip height to the trunk (and legs at the hip) | >= 30 mm (= fit trim distance) | that girth |
| feet apart | ankle joints, horizontal | 15-45 cm | < 15: volumes (thighs touch); > 45: hip |

- **Arm angles come from the per-group skeletons.** The fit gives each group of views its own arm rotation, so the
  base pose holds only part of the arm pose (on the synthetic test the base pose was 4-5 deg off in arm angle and 7-9
  deg off in swing). Fits from 2026-12-09 save `group_bone_heads` in fit_state.npz; the check uses the median over
  groups and reports the range over groups. Older fits fall back to the base pose (`arm_source` says which).
  Synthetic test (`test_fit_recovers_known_posture`, two runs): arm angle within 1.1 deg, swing within 2.0 deg of
  the truth; feet apart within 0.1 cm.
- **No chest clearance.** The chest slice is just under the armpit, where the arm meets the torso in any pose: 8 mm
  on Anny's own A-pose. The chest is only measured where the arms are separate loops.
- **Elbow bend is not checked.** Anny's rest pose already bends the elbow 42 deg between these joints, and the
  fitted bends (25-45 deg) are mostly that.
- Anny's own rest A-pose passes every check (arms 42 deg, swing 2 deg, feet 37 cm).
- The check runs on the representative ensemble member; the web list shows an A-pose column, the scan page a panel
  with the advice ("Lower the left arm to 20-50 deg..."), and the HTML report a "Capture pose" section.

## Standard A-pose avatar (`standard_pose.py`, 2026-12-09, display)

The avatar is shown in one standard A-pose whatever pose the person stood in. The fit separates SHAPE (6 Anny
phenotypes + scale) from POSE, so the fitted shape is re-evaluated with a fixed pose: arms 30 deg out, no swing,
both sides equal, feet 25 cm apart, spine/neck/pelvis/knees neutral, facing -y, soles on the floor
(`STANDARD`, `bodyscan-standard-apose-0.1`). Arm and leg rotations are solved per body (Adam, ~4 s) to hit the
targets exactly (achieved 30.0/30.0 deg, swing 0.0, feet 25.0 cm on ba10116ca4).

- Shape kept: the zero-pose skeleton rebuilt from fit_log.json phenotypes/scale matches the fit's stored rest
  skeleton within 0.07 mm (ba10116ca4); test `test_standard_body_keeps_shape_and_hits_pose`.
- Files per fit folder: `avatar_apose_colour.ply`, `avatar_apose_textured.glb` (same vertex order, colours, texture
  and part labels as the scanned-pose avatars; only positions change), `standard.json`. Made by the web runner and
  `dt scan-run`, else on first open (one bake at a time, `_BAKE_LOCK`). The viewer defaults to "Standard A-pose"
  and offers "Pose as scanned".
- **Measurements stay on the scanned-pose fit.** Tested on 68 fits (girths + total volume on both bodies, grouped by
  recording and fit version): the standard pose did not make values steadier, e.g. ba10116ca4 fit 0.7 (n=29) SD
  waist/hip/chest/volume 3.08/3.03/1.75 cm/3.70 L scanned vs 3.15/2.76/1.83/3.72 standard; fit 0.6 (n=13)
  3.34/3.42/2.32/5.08 vs 3.37/3.16/2.60/5.28. The spread is in the fitted shape, not the pose. Re-posing moves the
  values a little (chest -0.1 to -1.1 cm, volume up to -0.75 L, from skinning), and the scanned pose is the one the
  scan surface constrained. So the standard pose is display only; the A-pose check still flags scans out of pose.

## Per-group spine/pelvis freedom: tried, not adopted (2026-12-09)

Question: does sway (the trunk bending differently while the person turns) cause the remaining girth spread? Test:
`FitParams.group_bones` (default `GROUP_BONES`, arms only; now a parameter, default behaviour unchanged) set to
B = arms + `spine03`, `neck01` and C = B + `root`, so each of the 9 view groups may bend the trunk on its own.
ba10116ca4, 6 stage-5 keyframe sets (bin phases 0, 1/6, 1/3, 1/2, 2/3, 5/6, copies of the recording), fit 0.8, one
fit per set and variant (18 fits, scratchpad script `sway_exp.py`):

| variant | mean waist / hip / chest cm, vol L, height cm | SD | range | residual median mm |
|---|---|---|---|---|
| A arms (fit 0.8) | 91.8 / 103.7 / 98.9 / 73.9 / 172.4 | 0.85 / 0.72 / 0.52 / 0.99 / 0.43 | 2.4 / 2.0 / 1.5 / 3.0 / 1.2 | 11.88 |
| B + spine, neck | 97.8 / 108.8 / 100.8 / 80.5 / 175.1 | 1.11 / 0.67 / 0.78 / 1.10 / 0.77 | 3.2 / 1.8 / 2.4 / 2.9 / 2.2 | 11.27 |
| C + spine, neck, root | 97.8 / 108.7 / 100.8 / 80.1 / 174.5 | 0.89 / 0.56 / 0.62 / 0.61 / 0.89 | 2.5 / 1.5 / 1.9 / 1.9 / 2.4 | 11.27 |

Result: no steadier girths (waist and chest SD go up, hip and volume a little down, height SD doubles), the residual
drops only 0.6 mm, and all girths jump by +6.0 / +5.1 / +1.9 cm and volume by +6.6 L. Freeing the trunk per group
lets each group's trunk lean into its own doubled surface, and the shared shape grows to cover all of them: the fit
gets looser, not more exact. Kept A. Which absolute level is right can only be decided against the tape.
Also measured: under fit 0.8 the girth SD over 6 keyframe sets is 0.85 / 0.72 / 0.52 cm, much smaller than the
2.9 / 2.6 / 1.8 cm of fit 0.7 over varied floor seeds ("Processing spread and fit 0.7"). The two vary different
things (keyframe phase here, floor seed there; one recording), so this is not yet a like-for-like improvement claim.

## Avatar display (2026-12-09, display only)

Nothing in a report comes from these files; they only make the web avatar look like the scanned person.

- `display.py` (display-0.1): per-vertex colours of the fitted mesh from the coloured fused cloud (median of points
  within 3 cm whose normal agrees), body part per vertex (same skinning-weight parts as the segment volumes), facing
  direction from the arm centroids. ba10116ca4 (run_20261209T062305Z): 87.1 % of vertices coloured directly, 10.9 %
  from neighbours, 2.1 % grey; 7.6 s.
- `texture.py` (texture-0.1): 2048 x 2048 texture atlas on Anny's own UVs, baked from the full-resolution RGB
  keyframes. A texel takes a keyframe's colour only if it faces the camera (cos > 0.45), the camera ray reaches it
  first (raycast, 1 cm), and the LiDAR depth agrees within 4 cm at the pixel and its 3 x 3 neighbours (without the
  neighbour check, wall colour streaked the body outline). Weight cos^6. Same scan: 69.9 % of texels seen in 36
  keyframes, rest blended into the per-vertex colours; ~30 s. Limits: one fitted pose for all keyframes (sway blurs
  detail, e.g. inner legs), loose clothing is colour on the fitted body, not geometry.
- Web: `BodyAvatar.jsx` (360 deg turn, Front/Side/Back, "As scanned" or "Segment fat" from the BCM categories, timeline
  over readings, DEMO readings from `demoReadings.js` that are never saved or reported).

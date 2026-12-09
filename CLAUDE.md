# CLAUDE.md

Direction reset on **2026-12-07**. The only base for future work is these two documents:

1. [docs/plan/technical_plan.md](docs/plan/technical_plan.md): DIGITAL-TRACK Technical Plan (pipeline, Visbody
   mapping, stack, buy vs build, risks, next steps).
2. [docs/plan/stack_research.md](docs/plan/stack_research.md): Visbody-like body scan stack (licences, stage-by-stage
   stack, accuracy evidence).

Where this file and those documents disagree, the documents win; update this file to match.
All earlier direction (RGB-D pose-graph/TSDF measuring mesh, "template never measures", findings engine, no
turntable, no native app) is **legacy** and was removed on 2026-12-08: see "Legacy work" below.

## Project

DIGITAL-TRACK adds a LiDAR iPad 360-degree body scan next to the **Tanita BCM**, giving a Visbody-like report:
3D avatar, girths, posture and segment volumes, alongside Tanita's body composition.

- Client: Tanita. The BCM stays the core measurement; the scan assists it and does not replace it.
- Hardware: Tanita BCM and a LiDAR iPad (no Mac). Capture today: Stray Scanner.
- All processing runs in Python on a laptop or server; the iPad only captures.

## Pipeline (technical plan, "Our pipeline")

1. **Video input**: RGB video, LiDAR depth (~256 x 192), camera data from Stray Scanner.
2. **Frame sampling**: ~36 sharp, high-confidence keyframes, about one per 10 degrees of rotation.
3. **Person segmentation**: remove floor, walls, background (depth range + Open3D RANSAC floor removal as fallback).
4. **Depth to 3D points**: masked depth pixels -> points via intrinsics; one partial cloud per frame.
5. **Align and fuse**: register partial clouds into one 360-degree body with Open3D (ICP; optional TSDF/Poisson),
   clean and downsample.
6. **Body model fit**: fit **Anny** (default "anny" topology) to the fused cloud with our own PyTorch optimizer:
   shape shared across frames, small per-frame pose change to absorb sway; point-to-surface/Chamfer loss, shape
   prior, pose regulariser, optional keypoint term. Output: watertight rigged mesh, skeleton, body parts.
7. **Measure**: girths by plane slicing the fitted mesh at fixed vertex-ID landmarks (trimesh), posture from joint
   positions against the floor plane, per-part volumes from closed sub-meshes (skinning-weight segmentation).
8. **Combine with Tanita BCM**: join scan results with BCM composition into one report (web dashboard or PDF).

Stages 5 and 6 are the hard engineering (no turntable angle). The fitted model is what absorbs sway.

## Open decisions (from the plan)

- Rotation: A motorised turntable (>= 150 kg, ArUco markers on the edge for exact angle), B person turns on a floor
  marker, C person stands still and operator walks around. Decide after the first results.
- Own capture app later (Swift Playgrounds on iPad first; cloud Mac or Expo as alternatives). Stray Scanner until then.
- Keypoints: Apple Vision 3D body pose (on-device only) cross-checked with fitted Anny joints.
- Tanita BCM model and data export path (USB, RS-232, Bluetooth, CSV): confirm with the client.
- Prism Labs stays the buy fallback (ask about iPad/LiDAR support and data ownership).

## Licence rules (stack research)

- Allowed: Stray Scanner (MIT), Open3D (MIT), Anny default topology (Apache 2.0, assets CC0), own PyTorch code,
  Apple Vision API. Unverified until the LICENSE file is read and recorded: MediaPipe, MMPose/RTMPose, MHR
  weights.
- Never in the product without a paid licence: SMPL, SMPL-X, STAR, SUPR, SKEL, Anny "smplx" topology, SMPLify-X,
  VIBE, PARE, IP-Net, LoopReg, PTF, OpenPose, BundleFusion, SMPL-Anthropometry (needs SMPL files). Research code may
  be read as an algorithm reference only.
- Keep a dependency licence register; ship MIT/Apache notices; mark changed Apache-2.0 files.
  Register: [docs/licence_register.md](docs/licence_register.md) (2026-12-08; trimesh verified MIT; the dev ffmpeg is a
  GPL-3.0 build: never ship it, use an LGPL decode-only build).

## Claims and health wording

- Body composition comes only from the Tanita BCM. Never claim geometry measures fat, muscle or internal composition.
- Posture is wellness screening, never diagnosis; scoliosis-style output only as screening. Sagittal pelvic tilt is
  approximate.
- Accuracy: published iPad LiDAR on living people shows about +/-3 cm limits of agreement. Quote no accuracy better
  than that until our own tape-measure validation (and ISO 20685-1 tolerances) supports it.

## Next steps (technical plan)

- [ ] Ask Tanita how the BCM exports data, and for the model number
- [ ] Capture 5 to 10 test scans with Stray Scanner in an A-pose against a plain backdrop
- [x] Build stages 2 to 5 in Python: frame sampling, segmentation, point clouds, Open3D fusion
      (2026-12-07: `digitaltrack/bodyscan/`, `dt scan-fuse`; run on 2 real recordings, sway left for stage 6;
      status and measured limits in [docs/bodyscan_pipeline.md](docs/bodyscan_pipeline.md))
- [x] Fit Anny to the fused cloud and compute waist, hip and chest girths
      (2026-12-07: `dt scan-fit`, `dt scan-measure`; synthetic girths within 7 mm; real girths sensitive to the
      fit by ~5 cm and flagged; needs the tape comparison below)
- [x] Stage 8 report: scan girths + one Tanita BCM reading in JSON and HTML
      (2026-12-07: `dt scan-report`; BCM via the tolerant CSV importer until Tanita's real export is known;
      posture and segment volumes added the same day: volumes repeat within 0.6 %, posture does NOT repeat
      (head angle 4.6 vs 8.7 deg on one recording). 2026-12-08 fit 0.4: pelvis, collarbones, knees free with a
      twist prior; fit 0.5 heading from frontal faces in the RGB keyframes; fit 0.6 floor contact (12-02 feet
      were 27 cm below the floor). 12-01 runs agree within 1 cm / 2.3 deg; needs tape + a repeat capture
      2026-12-08: the pipeline is now deterministic. Open3D's threaded floor RANSAC was replaced by a seeded one: the
      same recording gave chest 96.0 vs 98.3 cm before the fix; now girths repeat within 0.4 mm. See
      docs/bodyscan_pipeline.md "Determinism".
      Processing spread (same recording, floor seed varied): girth SD 3.9/4.0/2.7 cm under fit 0.6. Fit 0.7 (annealed
      trimmed loss) brings it to 2.9/2.6/1.8 cm and volume SD 6.1 -> 3.1 L. Still as large as the +/-3 cm LoA:
      next is median-of-K processing or the per-frame pose fit. See "Processing spread and fit 0.7".
      2026-12-09 median of K: `dt scan-run` / web default K=3 (bin_phase keyframe sets, ensemble.py); reports median
      + range, flags range > provisional SPREAD_LIMITS. First real run: waist/hip/chest 91.0/103.5/99.1 cm, ranges
      2.3/1.9/0.5 cm, 391 s.
      2026-12-09 body avatar viewer (BodyAvatar.jsx, bodyscan/display.py): fitted avatar with colours from the scan's
      own fused cloud (87 % of vertices seen directly on ba10116ca4), 360° turn, segment-fat view from BCM categories,
      timeline; DEMO readings (frontend only, assumptions in demoReadings.js, never saved or reported).
      Fit 0.8 (2026-12-09): heading starts compared on the untrimmed loss. Fit 0.7 fitted the synthetic body 180 deg
      round without a face hint (posture mirrored, test_fit_recovers_known_posture failed); real 0.7 fits used the
      face hint and were not affected (8-22 deg off the face). Synthetic margin now front 0.034 vs back 0.046
      (untrimmed) instead of 0.0238 vs 0.0242 (trimmed). OPEN: the posture test failed once in a slow full-suite run
      (211 s), then passed 5 times in a row; detail not captured.
      2026-12-09 texture (bodyscan/texture.py, texture-0.1): 2048^2 UV atlas (Anny UVs, CC0) baked from the 1920x1440
      RGB keyframes with raycast visibility + 3x3 LiDAR depth agreement (stops wall colour at the outline); 70 % of
      texels seen on ba10116ca4, rest blended from the per-vertex colours; ~30 s; served as avatar_textured.glb.
      2026-12-09 stage 2: loops that agree are re-used as certain edges when Open3D prunes them all (85 deg drift
      case; the failed run now passes).
      2026-12-09 A-pose check (measure.pose_check, apose-0.1, PROVISIONAL limits): arm angle/swing from the per-group
      fitted skeletons (fit_state group_bone_heads; synthetic within 2 deg), left/right difference, arm gap at
      waist/hip, feet apart; each pose error marks only the measurements it affects "not reliable" (flags "pose: ...")
      and gives advice; shown in web list/panel and report. The dress code is still to come from the user.
      2026-12-09 standard A-pose avatar (standard_pose.py): fitted shape re-posed to one fixed A-pose (arms 30 deg,
      feet 25 cm) for display, with the scan's own texture; viewer default. Tested on 68 fits: girths are NOT steadier
      in the standard pose (SD equal within ~0.3 cm), so measurements stay on the scanned-pose fit.
      2026-12-09 sway test, NOT adopted: per-group spine/neck(/root) freedom (FitParams.group_bones, default arms only)
      on 6 keyframe sets of ba10116ca4: no steadier (waist SD 0.85 -> 1.11/0.89 cm), girths +5-6 cm, volume +6.6 L,
      residual -0.6 mm only. Fit 0.8 stays. See docs/bodyscan_pipeline.md "Per-group spine/pelvis freedom".
      2026-12-09 standard outfits (frontend/src/garments/, DISPLAY ONLY): Segment fat look shows male tee + shorts or
      female racerback tank + shorts by profile sex (Male/Female toggle). Semi-transparent 3 mm shells from Anny faces,
      cut lines as data (garment_rules.json -> frontend/scripts/make_garments.py -> anny_garments.json). No backend
      module may read them (test_display_isolation.py); a before/after dt scan-run on ba10116ca4 was bit-identical.)
- [ ] Compare scan girths with tape measurements on the same people
      (tooling ready 2026-12-08: `dt scan-validate`, protocol + sheet in docs/capture_and_tape_protocol.md)
- [ ] Decide turntable vs free rotation based on the first results
- [ ] Try a small LiDAR capture app in Swift Playgrounds on the iPad
      (draft 0.1 written 2026-12-08 in capture-app/DTCapture.swiftpm, Stray-compatible output; UNTESTED, needs
      the iPad: see capture-app/README.md)
- [ ] Email Prism Labs about iPad support and data ownership, as the fallback option

## Working rules (kept from before; process, not direction)

- Never modify raw recordings (uploaded zips, unpacked Stray folders). Experiments work on copies.
- `data/`, `scans/` and `results/` are never committed. Scan data is sensitive personal data: pseudonymous IDs,
  local storage.
- Every reported number comes from a real run (logged command and parameters), never a placeholder or remembered value.
- Keep tests passing; run the suite after each change set and report the result line.
- Windows dev machine, Python 3.11, venv at `backend/.venv` (see README).

## Legacy work (removed 2026-12-08)

At the user's request (2026-12-08), all code, tests and docs not used by the new pipeline were removed:
- the RGB-D pose-graph/TSDF pipeline;
- measurement, findings, template avatar, synthetic sessions, schemas, the old tools and the old docs.

What stays:
- `rgbd/` (only `stray`, `track`, `views`, `upload`, `media`) and `validation/stats.py`;
- `api/` (uploads, readings, archive, the new scans router);
- `bodyscan/`.

The web app was rebuilt for the new flow: upload, scan job, results, then a BCM report.

- Full backup of the removed files plus the uncommitted diff: `C:\Users\icroc\Desktop\texti\DIGITAL_TRACK_legacy_backup_20261208.zip`
  (217 files plus `uncommitted_changes.patch`). Git history also has the committed versions.
- `git stash@{0}` (old findings/posture/Anny work) is kept. Do not drop it without asking.
- The `.claude/skills` (measurement-review, scan-dataset-check, validation-report) were rewritten for the new
  pipeline on 2026-12-08.

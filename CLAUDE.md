# CLAUDE.md

Direction reset on **2026-12-07**. The only base for future work is these two documents:

1. [docs/plan/technical_plan.md](docs/plan/technical_plan.md): DIGITAL-TRACK Technical Plan (pipeline, Visbody
   mapping, stack, buy vs build, risks, next steps).
2. [docs/plan/stack_research.md](docs/plan/stack_research.md): Visbody-like body scan stack (licences, stage-by-stage
   stack, accuracy evidence).

Where this file and those documents disagree, the documents win; update this file to match.
All earlier direction (RGB-D pose-graph/TSDF measuring mesh, "template never measures", findings engine, no
turntable, no native app) is **legacy**: see "Legacy work" below.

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
  Apple Vision API. Unverified until the LICENSE file is read and recorded: trimesh, MediaPipe, MMPose/RTMPose, MHR
  weights.
- Never in the product without a paid licence: SMPL, SMPL-X, STAR, SUPR, SKEL, Anny "smplx" topology, SMPLify-X,
  VIBE, PARE, IP-Net, LoopReg, PTF, OpenPose, BundleFusion, SMPL-Anthropometry (needs SMPL files). Research code may
  be read as an algorithm reference only.
- Keep a dependency licence register; ship MIT/Apache notices; mark changed Apache-2.0 files.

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
      (head angle 4.6 vs 8.7 deg on one recording); pelvis/knees not free in the fit, so not measured)
- [ ] Compare scan girths with tape measurements on the same people
- [ ] Decide turntable vs free rotation based on the first results
- [ ] Try a small LiDAR capture app in Swift Playgrounds on the iPad
- [ ] Email Prism Labs about iPad support and data ownership, as the fallback option

## Working rules (kept from before; process, not direction)

- Never modify raw recordings (uploaded zips, unpacked Stray folders). Experiments work on copies.
- `data/`, `scans/` and `results/` are never committed. Scan data is sensitive personal data: pseudonymous IDs,
  local storage.
- Every reported number comes from a real run (logged command and parameters), never a placeholder or remembered value.
- Keep tests passing; run the suite after each change set and report the result line.
- Windows dev machine, Python 3.11, venv at `backend/.venv` (see README).

## Legacy work (keep; delete only after the new plan is complete)

Everything built before 2026-12-07 stays in the repo, unchanged, and is **not** the direction:

- Code: `backend/src/digitaltrack/` (rgbd pose-graph + TSDF pipeline, measurement, experimental template/Anny avatar,
  api, frontend). New-plan code may reuse parts where they fit the stages above; otherwise build new modules beside it.
- Uncommitted findings/posture/Anny/subjects work: `git stash@{0}`. Do not drop the stash.
- Old direction: [docs/legacy/CLAUDE_until_2026-12-07.md](docs/legacy/CLAUDE_until_2026-12-07.md); old plan and
  status docs in `docs/` (poc_plan_digital_human_health.md, architecture.md, measurement_definitions.md, ...).
- Do not delete legacy code, docs, tests or the stash until the user says the new pipeline is complete.

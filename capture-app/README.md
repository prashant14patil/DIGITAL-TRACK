# DTCapture: LiDAR capture app (Swift Playgrounds, draft 0.1)

Plan step: "Try a small LiDAR capture app in Swift Playgrounds on the iPad". Stray Scanner stays the capture tool
until this app has passed the check below.

**Status: UNTESTED.** Written without a Mac or iPad, so it has never been compiled or run. Expect compile errors
and fix them in Swift Playgrounds.

## What it does

Records an ARKit session (LiDAR depth plus colour) in the **same folder layout as Stray Scanner**, so
`dt scan-fuse` reads it unchanged:

| file | content |
|---|---|
| `rgb.mp4` | colour video |
| `depth/NNNNNN.png` | 16-bit depth, millimetres |
| `confidence/NNNNNN.png` | confidence 0 / 1 / 2 |
| `odometry.csv` | ARKit pose and intrinsics per frame, same header as a real Stray export |
| `imu.csv` | accelerometer and gyroscope |
| `camera_matrix.csv` | 3 x 3 intrinsics |

- Frame n of the video, `depth/n.png` and odometry row n always belong together: if the video writer cannot take a
  frame, the whole frame is dropped and counted on screen.
- UI: live preview, 5 s countdown, recording counter, automatic stop after 75 s, then "Share recording" (Save to
  Files or AirDrop to the laptop).
- Recordings stay in the app's own storage on the iPad until shared. They are personal data: pseudonymous names
  only, delete them after copying.

## Install

1. Copy the `DTCapture.swiftpm` folder to the iPad (iCloud Drive or Files).
2. Open it in Swift Playgrounds 4.x and press Run.
3. Allow camera access.

Needs a LiDAR iPad (iPad Pro 2020 or later) and iPadOS 16 or later.

## Check before using it for scans

1. Record the **same setup** once with Stray Scanner and once with DTCapture: tripod, a person or a box, about
   60 s.
2. Run `dt scan-fuse <folder> --out results/bodyscan` on both. The Stray adapter checks the format while loading
   and reports any mismatch by name (bit depth, units, frame counts, column names).
3. Compare the two run logs:
   - floor distance below the camera, and gravity-up vs floor tilt (`stray.gravity_up_camera`, stage 3);
   - frames kept and frames dropped;
   - the stage-5 checks;
   - for the same person, the girths after `dt scan-fit`.
4. Only switch from Stray Scanner when these agree.

## Next, once it runs

Apple Vision 3D body pose (`VNDetectHumanBodyPose3DRequest`, iOS 17) on a few frames, saved next to the recording
as a keypoint file. The plan cross-checks these keypoints against the fitted Anny joints, a second source for
posture.

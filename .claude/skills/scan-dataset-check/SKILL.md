---
name: scan-dataset-check
description: Check a Stray Scanner recording (unpacked folder or uploaded zip) for completeness and integrity before dt scan-fuse. Use when importing or debugging a body-scan recording.
---

Given a recording path or an upload ID, check and report pass/fail per item. Never modify the data: work on the
unpacked copy (`data/real/uploads/<id>/extracted/`) or a copy of it.

1. Uploads: run `dt inspect-upload data/real/uploads/<upload_id>` and include its result (stored files and SHA-256).
2. Layout as in `backend/tests/fixtures/stray_real_layout`: `rgb.mp4`, `depth/NNNNNN.png`,
   `confidence/NNNNNN.png`, `odometry.csv`, `imu.csv`, `camera_matrix.csv`.
3. Counts agree: odometry rows = depth files = confidence files = video frames (ffprobe, the hidden first packet
   included).
4. Depth: 16-bit PNG, about 256 x 192, millimetres; fraction of zeros; confidence values only 0, 1, 2.
5. Intrinsics: camera_matrix.csv and odometry fx/fy/cx/cy match the rgb.mp4 size.
6. IMU present (gravity gives the vertical); iPad fixed (odometry translation small), as in the capture protocol.
7. Capture protocol (docs/capture_and_tape_protocol.md): whole body and some floor in view, about one full turn plus
   about 30° of overlap. Use `dt scan-fuse` stage-5 checks (`total_turn_deg`, `loop_closure`) when available.
8. Privacy: pseudonymous subject ID and label (no names); nothing under git.

Output a short table plus a list of blocking problems vs. warnings. Never "fix" by guessing missing values;
flag them.

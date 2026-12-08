# fixtures

Tiny committed test data.

* `stray_real_layout/`: the first 6 frames of a **real empty-scene** Stray Scanner recording (2026-11-25, fixed
  iPad, no person), copied verbatim (depth, confidence, odometry, IMU, camera matrix; no video). It locks in the
  real export layout for `rgbd/stray.py`. **Never edit it.**
* `support/` (in `tests/`, not here): the synthetic RGB-D scene generator and a fake fit folder, built on the fly
  into pytest temp directories. Nothing there is real data.

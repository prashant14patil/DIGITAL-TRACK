"""DIGITAL-TRACK body scan pipeline (direction of 2026-12-07; see docs/plan/technical_plan.md).

One module per plan stage:
  stage 2  keyframes.py  sharp, high-confidence keyframes, about one per 10 degrees of rotation
  stage 3  segment.py    floor plane (RANSAC, gravity-checked) + person segmentation
  stage 4  clouds.py     masked depth -> one partial point cloud per keyframe (floor frame, normals)
  stage 5  fuse.py       pairwise ICP + loop closure + pose graph -> one fused 360-degree cloud
  run      pipeline.py   stages 2-5 on a Stray Scanner folder, written to a run folder with run_log.json

The legacy rgbd/ package (pose graph from RGB features + TSDF) is kept unchanged and is not used here, except
for the Stray Scanner reader (rgbd/stray.py) and the RGBDView container.
"""

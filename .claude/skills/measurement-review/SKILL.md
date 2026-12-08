---
name: measurement-review
description: Review body-scan pipeline code (fusion, Anny fit, girths, volumes, posture, report) against this project's plan and rules. Use after writing or changing code in backend/src/digitaltrack/bodyscan/.
---

Review the changed code (or the path given) against CLAUDE.md and docs/plan/, and flag violations of:

- Raw recordings (uploaded zips, unpacked Stray folders) are only read; all outputs go to a new run_/fit_/report_ folder.
- Stray data read as specified: depth uint16 mm, confidence 0-2, intrinsics scaled from the rgb.mp4 size to the
  depth size, odometry row = depth file = video frame (hidden first packet included).
- Stage 5: every check has a value, a threshold and a status in run_log.json; no silent fallbacks.
- Stage 6 (Anny): default "anny" topology only (never "smplx"); shape shared across frames; pose changes bounded
  and regularised; the fit log records the version, parameters, heading choice, residuals and extent check.
- Girths: plane slices of the FITTED mesh at fixed vertex-ID landmarks; closed-loop perimeter; multiple loops
  handled explicitly; units, definition version, height, support and flags stored.
- Volumes: closed sub-meshes only, cut by skinning weights; sum check logged; never read as composition.
- Posture: only for joints that are free in the fit; reported as wellness screening, with the change from the
  model's rest pose; sagittal pelvic tilt marked approximate.
- Reliability flags propagate to every number; no accuracy better than ±3 cm is stated without our own tape data.
- No body-fat, muscle or internal-composition inference from geometry; composition only from the Tanita BCM.
- Licences: no SMPL/SMPL-X/STAR/SUPR/SKEL or other banned dependency (CLAUDE.md list); new dependencies go in
  docs/licence_register.md.
- Tests cover the change with known geometry (synthetic bodies, spheres, known joints).

Report findings by severity with file:line references. Don't rewrite working code; propose minimal fixes.

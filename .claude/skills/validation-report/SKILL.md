---
name: validation-report
description: Produce an accuracy and repeatability report of scan girths, height, volumes and posture against tape and stadiometer measurements. Use after a tape-validation round (docs/capture_and_tape_protocol.md).
---

Inputs: a filled copy of docs/templates/tape_sheet.csv (one row per scan: subject, scan, fit_dir, two tape readings
per girth, height_mm) and the conditions of the round.

1. Run `dt scan-validate <sheet.csv> --out results/validation/<round> --conditions "<clothing, pose, distance, backdrop>"`.
   It computes bias, Bland-Altman limits of agreement, MAE (all scans and `ok`-flagged only) and repeatability
   (within-subject SD, SDC95) for girths, volumes and posture.
2. Read its report and write the summary from those numbers only (CLAUDE.md: every number from a real run).

Rules: report bias and agreement, never correlation alone; state the sample size and conditions; the scan's
landmark definitions differ from the tape points, so say so; compare against the published ±3 cm for iPad LiDAR
as a reference, not as our result; list scans excluded by quality flags and why; never infer body composition.

Output a markdown summary with the table, key caveats, and what it means for the open decisions
(quality thresholds, showing posture, turntable vs free turning).

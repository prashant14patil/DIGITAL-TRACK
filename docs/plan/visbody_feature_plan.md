# Visbody features to bring into DIGITAL-TRACK: plan (2026-12-08)

Source: [visbody_internals_research.md](visbody_internals_research.md) (what Visbody's S30/M30/R60 offer) set against
the current pipeline status in [../bodyscan_pipeline.md](../bodyscan_pipeline.md). The base documents
([technical_plan.md](technical_plan.md), [stack_research.md](stack_research.md)) still win where they disagree.

Size: S = up to 1 day, M = 2 to 4 days, L = a week or more.

## 1. Feature gap at a glance

| Visbody feature | Where they have it | We have today | Action |
|---|---|---|---|
| Turntable capture, ~32 s, fixed depth camera | S30, M30 | iPad handheld or fixed, person turns freely | **Phase 1**: test a turntable (decision A) |
| 360° rotatable 3D avatar | all | front/side silhouettes in report.html | **Phase 2**: GLB export + 3D viewer |
| 9 to 13 girths | M30: 13 | waist, hip, chest (`bodyscan-girths-0.2`) | **Phase 2**: neck, upper arm, thigh, calf L/R |
| Waist-hip ratio, body shape type | M30 | – | **Phase 2**: derived from girths |
| 9-point static posture | M30, R60 | 5 indicators, posture does not repeat yet | **Phase 3**: make repeatable, then extend |
| Shoulder function (range of motion) | M30 | – | **Later / optional** (needs extra captures) |
| Body composition (BIA, 8 electrodes) | S30, M30 | Tanita BCM via CSV importer | **Phase 2**: real Tanita export when known |
| Segment volumes | – (not a headline Visbody feature) | 6 parts, repeat within 0.6 % | keep |
| History, before/after avatar, trend charts | M30: up to 8 tests | single scan report; repeatability in `dt scan-validate` | **Phase 4** |
| Report: A4 print, mobile page, operator back end | all | self-contained HTML | **Phase 4**: PDF + per-subject web view |
| Scan quality check / retake | implied | quality flags per stage | **Phase 1**: operator-facing pass/retake |
| Cloud storage | all | local only | **Not now** (sensitive data, keep local) |

## 2. Do NOT copy

- "Millimetre-level accuracy" claims. We stay at about ±3 cm until our tape validation says better.
- Fat, muscle or "BDA" composition from body shape. Composition comes only from the Tanita BCM.
- "Medical grade", scoliosis or spine diagnosis (R60 marketing). Posture is wellness screening only.
- AI health advice and recommendations (their "Kuafu" model): health-claim risk, out of scope.
- Their report look, names and branding. We design our own report.

## 3. Phases

### Phase 0: prove the numbers we already show (gates everything below)

The extra girths and posture points are worth nothing if the first three girths are not validated.
- [ ] Capture 5 to 10 people by [capture_and_tape_protocol.md](../capture_and_tape_protocol.md) with tape
      measurements, and 2 repeat captures per person.
- [ ] `dt scan-validate`: bias and limits of agreement for waist, hip and chest; repeatability of volumes and posture.
- Exit: girths within about ±3 cm limits of agreement, or a known cause if not.

### Phase 1: capture like Visbody (stages 1 to 5)

Visbody's whole design rests on a known rotation. This is where we gain most.
- [ ] **Turntable trial (M):** a manual lazy-susan board (≥150 kg) with ArUco markers on the edge first, a
      motorised turntable later; iPad fixed on a tripod at hip height.
- [ ] **Angle from markers (M):** detect the ArUco markers in the RGB keyframes and use the angle as the pose prior
      in stage 5 (it replaces texture tracking and loop closure as the main source). OpenCV ArUco is Apache 2.0;
      record it in the licence register.
- [ ] **Compare (S):** on the same people, measure turntable vs free turn: split-half P95, girth repeat, scan time.
      Decide rotation option A/B/C in the plan from these numbers.
- [ ] **Operator pass/retake (S):** one verdict at the end of `dt scan-fuse` (turn coverage, gaps, doubled
      surfaces) so the operator rescans on the spot, as at a Visbody machine.

### Phase 2: richer measurement and the 3D avatar (stages 6 to 8)

- [ ] **More girths (M):** add neck, upper arm L/R, thigh L/R, calf L/R to `measure.py`, each at fixed Anny vertex
      landmarks. Limbs need a slice plane normal to the bone axis, not a horizontal one. Bump the definitions to
      `bodyscan-girths-0.3`; add the new girths to the tape sheet and protocol.
- [ ] **Waist-hip ratio and shape type (S):** WHR from waist/hip, plus a descriptive shape label from girth ratios.
      Wording: "body shape", never health risk beyond accepted WHR wording.
- [ ] **3D avatar (M):** export the fitted Anny mesh as GLB (trimesh) and embed a rotatable viewer in report.html,
      with girth rings drawn on the mesh. Use `<model-viewer>` (Apache 2.0) or three.js (MIT), bundled offline.
      Anny default topology only (Apache 2.0, CC0 assets).
- [ ] **Tanita BCM real import (S to M):** once Tanita confirms the model and export path, replace the tolerant CSV
      reader with the real format; keep "values exactly as exported".

### Phase 3: posture to Visbody level (stage 7)

Visbody's 9 points: head forward, head tilt, high/low shoulder, round shoulders, pelvic tilt (side), pelvic forward
tilt, knee alignment (X/O legs) L/R, whole-body lean.
- [ ] **Make the current indicators repeat first (M):** add a keypoint term from Apple Vision 3D body pose or RGB
      2D keypoints (licence-checked) to the fit, then re-run the repeat captures from Phase 0.
      Exit: head forward angle SDC95 well below the 8 deg measured now.
- [ ] **Extend (M):** pelvis side tilt, knee alignment angles and whole-body lean from the freed joints (fit 0.4);
      round shoulders from shoulder-joint vs C7 offset. Sagittal pelvic tilt stays marked "approximate".
- [ ] **Show in report** only the indicators that pass the repeat test; the rest stay in "not measured".

### Phase 4: product features around the scan

- [ ] **Subject history (M):** per pseudonymous subject ID, keep every scan + BCM reading; trend table and charts
      for girths, volumes, weight and fat % (from the BCM).
- [ ] **Before/after avatar (M):** two fitted meshes of the same person overlaid in the viewer, with a colour map of
      surface change (same Anny topology, so the vertices match one to one).
- [ ] **Report formats (M):** A4 PDF from the HTML (print CSS or a headless browser), and a per-subject web page
      from the existing FastAPI backend for the operator. All storage stays local.

### Later / optional

- Shoulder range-of-motion test (needs extra posed captures and its own validation).
- Own capture app with a guided 32 s scan and live coverage feedback (plan: Swift Playgrounds).
- Motorised turntable synced to the capture app.

## 4. Order and dependencies

```
Phase 0 (tape + repeat) ──► Phase 2 girths/WHR ──► Phase 4 history
Phase 1 (turntable)     ──► re-run Phase 0 ──► rotation decision
Phase 2 avatar + BCM    (independent, can start now)
Phase 3 posture         (needs Phase 0 repeat captures)
```

Can start right now without new captures: 3D avatar viewer, girth code for the new sites (checked on the synthetic
body first), WHR, PDF report. Needs people in front of the scanner: Phase 0, turntable comparison, posture repeat.

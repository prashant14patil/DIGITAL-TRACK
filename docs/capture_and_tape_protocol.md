# Capture and tape protocol (first validation round)

Purpose: the plan's next step, "compare scan girths with tape measurements on the same people". Without this, no
accuracy can be stated (CLAUDE.md: nothing better than the published +/-3 cm). Target: 5 to 10 people, 2 scans each.

## Per person

1. **ID**: a pseudonymous code (P01, P02, ...). No names anywhere: not in the sheet, file names or folder names.
2. **Height**: barefoot, on a stadiometer or against a wall with a set square, in mm. This is the scale check.
3. **Tape**: before scanning, same clothing as in the scan. The same person measures everyone. Take 2 readings of each
   girth, in mm. Tape horizontal and snug, not pressing in. Read at the end of a normal breath out.
   - **Waist**: halfway between the lowest rib and the top of the hip bone.
   - **Hip**: the widest point over the buttocks, seen from the side.
   - **Chest**: the fullest part of the chest, just below the armpits. Arms down once the tape is in place.
   Our scan definitions are model landmarks, not these tape points: the difference is part of what the study measures.
4. **Scan 1**: Stray Scanner, iPad fixed on a tripod, portrait, about 1.5 to 2 m away. The whole body and some floor
   must be in view. Plain backdrop, even light.
   - **Clothing**: close-fitting, ideally with some pattern or print. The turn is tracked from texture, so plain
     black or plain white clothing can fail. Shorts or leggings rather than jeans. Hair tied up.
   - **Barefoot** (or thin socks), no shoes. The body model has bare feet and the fit sets its soles on the floor:
     a shoe sole makes the fitted body 2-3 cm too low. Shoes and jeans were the worst-fitting regions on the
     2026-12-01/02 recordings (10 % of points 3-6 cm off at the feet).
   - **Pose**: A-pose, held for the whole turn. The scan checks it after the fit (`pose_check` in
     measurements.json) and marks every measurement a pose error affects as not reliable, so a scan out of
     A-pose has to be repeated:
     - both arms straight, 30 to 45 degrees out from the body (check limits 20-50), the **same on both sides**
       (difference at most 15), at the sides of the body, not swung forward or back (at most 20);
     - a clear gap between arm and body at waist and hip height (a fist-width; the check needs at least 3 cm);
       hands do not touch the thighs;
     - feet hip-width apart, about 20 to 30 cm between the ankles (check limits 15-45 cm), weight on both feet;
     - stand tall, look ahead, breathe normally; do not hold the breath or pull the belly in.
     The operator watches the arms during the turn: people tend to drop or swing one arm as they step round.
   - **Turn**: in place on a floor mark, slowly, in small steps, one full turn in about 40 to 60 s. Keep turning
     about 30 degrees past the start position: the overlap is what closes the loop.
5. **Scan 2**: step off, step back on, repeat step 4. This gives repeatability, which needs no tape.

## Afterwards

Process each recording (copies only; never change the raw recordings):

```
dt scan-fuse <stray folder> --out results/bodyscan
dt scan-fit results/bodyscan/<rec>/run_<UTC>
```

Fill one row per scan in a copy of [templates/tape_sheet.csv](templates/tape_sheet.csv):
`subject, scan, fit_dir (the fit_<UTC> folder), waist_1, waist_2, hip_1, hip_2, chest_1, chest_2, height_mm`.
Keep the filled sheet with the scan data in local storage only, never in git.

```
dt scan-validate sheet.csv --out results/validation/round1 --conditions "clothing, pose, distance, backdrop"
```

The report shows, per girth and for fitted height vs stadiometer:
- bias, limits of agreement and MAE: on all scans, and separately on girths flagged `ok`;
- repeatability (within-subject SD and SDC95) of girths, segment volumes and posture indicators.

These numbers decide:
- whether the provisional quality thresholds hold;
- whether posture can be shown;
- turntable or free turning (plan open decision).

# frontend: body scan web app

React + Vite + three.js page served by `dt serve`. It follows the plan's pipeline (docs/plan/technical_plan.md):

1. **New scan**: upload one Stray Scanner `.zip` (pseudonymous subject ID, consent tick). The zip is stored
   byte-for-byte; the server unpacks a copy and runs stages 2-7 three times with different keyframe sets
   (`dt scan-run`, median of 3; set `DIGITALTRACK_ENSEMBLE_K` to change K) as one background job. Progress is shown
   live.
2. **Scans**: list of fitted scans; detail with the fitted Anny avatar (3D), chest/waist/hip girths (median and
   processing range) with reliability and flags, segment volumes, posture indicators (wellness screening, change from model rest), and
   the quality checks behind the flags.
3. **Tanita BCM**: enter or import BCM readings (stored as typed, nothing computed).
4. **Report**: on a scan, pick a BCM reading and make the stage-8 report (`report.html`, opened in a new tab).
5. **Recordings**: uploaded zips; deleting one also deletes the scan results made from it (after a confirm).

Every number on the page comes from the backend's result files; the page computes nothing.

## Run (Windows, PowerShell, from the repository root)

```powershell
backend\.venv\Scripts\python.exe -m pip install -e "backend[dev]"
cd frontend; npm install; npm run build; cd ..
backend\.venv\Scripts\dt.exe serve          # then open http://127.0.0.1:8000
```

Development with hot reload: run `dt serve --port 8765`, then `cd frontend; npm run dev` and open
http://127.0.0.1:5173 (Vite forwards `/api` to port 8765; override with `DT_API`).

## Files

`App.jsx` (tabs, recordings, jobs), `NewScan.jsx`, `ScanResults.jsx`, `PlyViewer.jsx`, `ReadingsPanel.jsx`,
`CaptureGuide.jsx`, `api.js`, `bcmFields.js`, `ui.jsx`, `styles.css`, `BodyAvatar.jsx`, `demoReadings.js`.

## Standard outfits on the body avatar (display only, 2026-12-09)

In the "Segment fat" look the avatar wears a standard outfit, picked from the profile's sex (Male/Female toggle on
the viewer; no sex in the profile shows the male outfit and says so):

- male: fitted short-sleeve crew-neck T-shirt (sleeve a third down the upper arm, hem at the hip line) + mid-thigh
  compression shorts;
- female: fitted full-length racerback tank (modest front scoop, hem at the hip line) + the same shorts.

Each garment is a thin shell made from the body mesh's own faces in that region, 3 mm out along the normals, drawn as
a semi-transparent tint (pale sage shirt, darker sage shorts, lighter trim at the edges) so the segment colours show
through. The body mesh itself is never changed, nothing is saved or sent to the backend, and no backend module reads
the garments (`backend/tests/unit/test_display_isolation.py`).

- `src/garments/garment_rules.json`: the cut lines (hem, sleeve, leg, neckline, tank straps) as editable numbers.
- `scripts/make_garments.py`: evaluates the rules on the Anny template and writes `src/garments/anny_garments.json`
  (faces + a signed edge field per face corner). Run after editing the rules:
  `backend\.venv\Scripts\python frontend\scripts\make_garments.py`, then `npm run build`.
- `src/garments/outfits.js` (sex -> outfit, tints, decoding/validation) and `src/garments/shell.js` (three.js shell,
  clipped smoothly at the garment edge).
- Tests: `npm test` (node's built-in runner, no extra dependency).

## Rules built in

- Local only (binds 127.0.0.1). No authentication.
- Person recordings need the consent tick and a pseudonymous subject ID (letters, digits, `-`, `_`; never a name).
- Body composition is shown only from the Tanita BCM; geometry is never presented as fat or muscle.

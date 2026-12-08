# frontend: body scan web app

React + Vite + three.js page served by `dt serve`. It follows the plan's pipeline (docs/plan/technical_plan.md):

1. **New scan**: upload one Stray Scanner `.zip` (pseudonymous subject ID, consent tick). The zip is stored
   byte-for-byte; the server unpacks a copy and runs stages 2-7 (`dt scan-fuse` + `dt scan-fit`) as one background
   job. Progress is shown live.
2. **Scans**: list of fitted scans; detail with the fitted Anny avatar (3D), chest/waist/hip girths with
   reliability and flags, segment volumes, posture indicators (wellness screening, change from model rest), and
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
`CaptureGuide.jsx`, `api.js`, `bcmFields.js`, `ui.jsx`, `styles.css`.

## Rules built in

- Local only (binds 127.0.0.1). No authentication.
- Person recordings need the consent tick and a pseudonymous subject ID (letters, digits, `-`, `_`; never a name).
- Body composition is shown only from the Tanita BCM; geometry is never presented as fat or muscle.

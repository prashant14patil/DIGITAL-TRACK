// Scan results (stages 6-7) and the combined report with one Tanita BCM reading (stage 8).
// Every number shown is read from the backend's result files; nothing is computed or estimated here.
import { useEffect, useState } from "react";
import { api, stampOf } from "./api.js";
import BodyAvatar from "./BodyAvatar.jsx";
import PlyViewer from "./PlyViewer.jsx";
import { SectionHead } from "./ui.jsx";

const GIRTHS = [["chest", "Chest"], ["waist", "Waist"], ["hip", "Hip"]];
const PARTS = { head_neck: "Head and neck", trunk: "Trunk", left_arm: "Left arm", right_arm: "Right arm",
  left_leg: "Left leg", right_leg: "Right leg" };
const POSTURE = {
  shoulder_height_difference_cm: ["Shoulder height difference", "cm"],
  trunk_side_lean_deg: ["Trunk side lean", "°"], trunk_forward_lean_deg: ["Trunk forward lean", "°"],
  head_forward_cm: ["Head forward", "cm"], head_forward_angle_deg: ["Head forward angle", "°"],
  head_side_tilt_deg: ["Head side tilt", "°"], pelvis_side_tilt_deg: ["Pelvis side tilt", "°"],
  pelvis_forward_tilt_deg: ["Pelvis forward tilt (approximate)", "°"],
  knee_angle_left_deg: ["Left knee angle", "°"], knee_angle_right_deg: ["Right knee angle", "°"],
};
const pretty = (k) => k.replaceAll("_", " ");
// pipeline values: "ok" | "not reliable" (| "not assessed")
const relClass = (r) => (r === "ok" ? "ok" : r === "not reliable" ? "bad" : "warn");

function processingNote(m) {
  const e = m?.ensemble;
  if (!e) return "single processing run (spread unknown)";
  return `${e.note}${e.failed?.length ? `, ${e.failed.length} failed` : ""}; ranges show how much the processing alone moves each value`;
}

export function ScanList({ scans, onOpen, selected }) {
  if (!scans.length) return <p className="empty">No scans yet. Upload a Stray Scanner recording under “New scan”.</p>;
  return (
    <div className="table-wrap">
      <table className="rtable">
        <thead><tr><th>Fitted</th><th>Recording</th><th>Chest</th><th>Waist</th><th>Hip</th><th>Volume</th><th>Reliability</th><th>A-pose</th><th>Processing</th><th>Report</th></tr></thead>
        <tbody>
          {scans.map((s) => (
            <tr key={s.id} className={s.id === selected ? "on" : ""} onClick={() => onOpen(s.id)} style={{ cursor: "pointer" }}>
              <td>{stampOf(s.fit)}</td>
              <td className="mono">{s.recording}</td>
              {GIRTHS.map(([k]) => <td key={k}>{s.girths_cm?.[k] != null ? `${s.girths_cm[k]} cm` : "–"}</td>)}
              <td>{s.volume_total_l != null ? `${s.volume_total_l} L` : "–"}</td>
              <td>{s.reliability.map((r) => <span key={r} className={`pill ${relClass(r)}`}>{r}</span>)}</td>
              <td>{s.pose ? <span className={`pill ${s.pose === "ok" ? "ok" : "bad"}`}>{s.pose}</span> : <span className="muted">not checked</span>}</td>
              <td className="muted">{s.processing}</td>
              <td>{s.has_report ? "yes" : "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ScanDetail({ id, readings, onChanged }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState("");
  useEffect(() => {
    let live = true;
    setD(null); setErr("");
    api.scan(id).then((x) => live && setD(x), (e) => live && setErr(e.message));
    return () => { live = false; };
  }, [id]);
  if (err) return <p className="bad">{err}</p>;
  if (!d) return <p className="muted">Loading…</p>;
  const m = d.measurements || {};
  const reload = async () => { setD(await api.scan(id)); onChanged?.(); };

  return (
    <div className="stack">
      <section className="card">
        <SectionHead step={`Scan · ${stampOf(d.fit)}`} title={`Recording ${d.recording}`}
          desc={`${d.fit_version || "fit"} · fitted body height ${d.height_cm ?? "–"} cm · ${processingNote(m)}`} />
        <PoseCheck pc={m.pose_check} />
        <div className="scan-grid">
          <PlyViewer url={api.avatarUrl(id)} />
          <div>
            <h3>Girths</h3>
            <Girths g={m.girths || {}} />
            <h3>Segment volumes</h3>
            <Volumes v={m.volumes} />
          </div>
        </div>
      </section>
      <section className="card">
        <SectionHead title="Body avatar"
          desc="The scanned person's fitted body, turning 360°: as scanned (colours from the scan's own camera images) or with Tanita BCM segment fat. Composition values come only from the BCM." />
        <BodyAvatar scanId={id} readings={readings?.readings} heightCm={d.height_cm} sex={readings?.profile?.sex} />
      </section>
      <section className="card">
        <SectionHead title="Posture (wellness screening, not a diagnosis)"
          desc="From the fitted skeleton. Compare visits of the same person; “change from model rest” removes the body model's own resting posture." />
        <Posture p={m.posture} />
      </section>
      <section className="card">
        <SectionHead title="Report with Tanita BCM"
          desc="Body composition comes only from the Tanita BCM reading you choose; the scan adds shape, girths, volumes and posture." />
        <ReportMaker id={id} d={d} readings={readings} onMade={reload} />
      </section>
      <section className="card">
        <SectionHead title="Quality checks" desc="Why a number is flagged. Shown as logged by the pipeline." />
        <Checks d={d} />
      </section>
    </div>
  );
}

// Stage-7 A-pose check: how far the person stood from the protocol A-pose and which numbers that affects.
function PoseCheck({ pc }) {
  if (!pc) return <p className="muted small">A-pose not checked for this fit (measured before the check existed; re-measure to add it).</p>;
  const x = pc.measured || {};
  const L = pc.limits || {};
  const out = (v, lo, hi) => v != null && (v < lo || v > hi);
  const rows = [
    ["Left arm out from the body", x.arm_angle_left_deg, "°", `${L.arm_angle_min_deg}–${L.arm_angle_max_deg}°`,
      out(x.arm_angle_left_deg, L.arm_angle_min_deg, L.arm_angle_max_deg)],
    ["Right arm out from the body", x.arm_angle_right_deg, "°", `${L.arm_angle_min_deg}–${L.arm_angle_max_deg}°`,
      out(x.arm_angle_right_deg, L.arm_angle_min_deg, L.arm_angle_max_deg)],
    ["Left arm forward (+) / back (−)", x.arm_forward_left_deg, "°", `within ±${L.arm_forward_max_deg}°`,
      out(x.arm_forward_left_deg, -L.arm_forward_max_deg, L.arm_forward_max_deg)],
    ["Right arm forward (+) / back (−)", x.arm_forward_right_deg, "°", `within ±${L.arm_forward_max_deg}°`,
      out(x.arm_forward_right_deg, -L.arm_forward_max_deg, L.arm_forward_max_deg)],
    ["Left/right arm difference", x.arm_asymmetry_deg, "°", `≤ ${L.arm_asymmetry_max_deg}°`,
      out(x.arm_asymmetry_deg, 0, L.arm_asymmetry_max_deg)],
    ["Feet apart (ankles)", x.feet_apart_cm, "cm", `${L.feet_apart_min_cm}–${L.feet_apart_max_cm} cm`,
      out(x.feet_apart_cm, L.feet_apart_min_cm, L.feet_apart_max_cm)],
  ];
  Object.entries(x.arm_clearance_mm || {}).forEach(([g, per]) => Object.entries(per).forEach(([side, v]) =>
    rows.push([`${side[0].toUpperCase()}${side.slice(1)} arm gap to body at ${g} height`, v, "mm",
      `≥ ${L.arm_clearance_min_mm} mm`, v != null && v < L.arm_clearance_min_mm])));
  const ok = pc.status === "ok";
  return (
    <div className={`pose-check ${ok ? "ok" : "bad"}`}>
      <p><span className={`pill ${ok ? "ok" : "bad"}`}>{ok ? "A-pose ok" : "not in A-pose"}</span>{" "}
        {ok ? "The person stood within the capture A-pose." :
          "The person did not hold the capture A-pose. Measurements it affects are marked not reliable; a new scan in A-pose is advised."}</p>
      {!ok && pc.advice?.length > 0 && <ul className="advice">{pc.advice.map((a) => <li key={a}>{a}</li>)}</ul>}
      <details>
        <summary className="small">Pose details ({x.arm_source || "fitted body"})</summary>
        <table className="measure-table">
          <thead><tr><th>Pose</th><th>Measured</th><th>A-pose target</th></tr></thead>
          <tbody>
            {rows.map(([label, v, unit, target, bad]) => (
              <tr key={label} className={bad ? "bad-row" : ""}>
                <td>{label}</td><td>{v != null ? `${v} ${unit}` : "– (no arm at this height)"}</td><td className="muted">{target}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">Targets are provisional (capture protocol), not yet tied to measured girth error.
          Arm angles from the fitted body agree with a known synthetic body within about 2°.</p>
      </details>
    </div>
  );
}

function Girths({ g }) {
  return (
    <table className="measure-table">
      <thead><tr><th>Girth</th><th>Value</th><th>Height</th><th>Reliability</th></tr></thead>
      <tbody>
        {GIRTHS.map(([k, label]) => {
          const x = g[k];
          if (!x) return null;
          return (
            <tr key={k}>
              <td>{label}</td>
              <td>{x.value_m != null ? `${(x.value_m * 100).toFixed(1)} cm` : "not computed"}
                {x.processing_spread && <small className="muted"> (range {(x.processing_spread.range * 100).toFixed(1)})</small>}</td>
              <td>{x.height_m != null ? `${(x.height_m * 100).toFixed(0)} cm` : "–"}</td>
              <td>
                <span className={`pill ${relClass(x.reliability)}`}>{x.reliability || "not assessed"}</span>
                {x.flags?.length > 0 && <ul className="flags">{x.flags.map((f) => <li key={f}>{f}</li>)}</ul>}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function Volumes({ v }) {
  if (!v) return <p className="muted">Not computed for this fit.</p>;
  return (
    <>
      <table className="measure-table">
        <tbody>
          {Object.entries(v.parts || {}).map(([k, p]) => (
            <tr key={k}><td>{PARTS[k] || pretty(k)}</td><td>{p.value_l != null ? `${p.value_l} L` : "–"}</td></tr>
          ))}
          <tr><td><strong>Whole body</strong></td><td><strong>{v.total_l} L</strong>
            {v.processing_spread && <small className="muted"> (range {v.processing_spread.range.toFixed(2)})</small>}</td></tr>
        </tbody>
      </table>
      <p className="muted small">Geometry of the fitted body only; it says nothing about fat or muscle.
        {v.flags?.length > 0 && ` Flags: ${v.flags.join("; ")}.`}</p>
    </>
  );
}

function Posture({ p }) {
  if (!p) return <p className="muted">Not computed for this fit.</p>;
  const ind = p.indicators || {};
  return (
    <>
      <table className="measure-table">
        <thead><tr><th>Indicator</th><th>Value</th><th>Change from model rest</th><th>Sign</th></tr></thead>
        <tbody>
          {Object.entries(ind).map(([k, x]) => {
            const [label, unit] = POSTURE[k] || [pretty(k), ""];
            return (
              <tr key={k}>
                <td>{label}</td>
                <td>{x.value != null ? `${x.value} ${unit}` : "–"}
                  {x.processing_spread && <small className="muted"> (range {x.processing_spread.range})</small>}</td>
                <td>{x.change_from_rest != null ? `${x.change_from_rest} ${unit}` : "–"}</td>
                <td className="muted">{x.sign}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {p.not_measured && Object.keys(p.not_measured).length > 0 && (
        <p className="muted small">Not measured: {Object.entries(p.not_measured).map(([k, why]) => `${pretty(k)} (${why})`).join("; ")}</p>
      )}
      <p className="small"><span className={`pill ${relClass(p.reliability)}`}>{p.reliability || "not assessed"}</span>
        {p.flags?.length > 0 && <span className="muted"> {p.flags.join("; ")}</span>}</p>
    </>
  );
}

function ReportMaker({ id, d, readings, onMade }) {
  const fitDate = (/(\d{4})(\d{2})(\d{2})T/.exec(d.fit) || []).slice(1).join("-");
  const [rid, setRid] = useState("");
  const [subject, setSubject] = useState(d.latest_report?.subject_id || "");
  const [date, setDate] = useState(fitDate);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [made, setMade] = useState(null);
  const list = readings?.readings || [];

  const make = async () => {
    setBusy(true); setErr("");
    try {
      const r = await api.makeReport(id, { reading_id: rid || null, subject_id: subject, scan_date: date || null });
      setMade(r);
      await onMade();
    } catch (e) { setErr(e.message); } finally { setBusy(false); }
  };

  return (
    <>
      <div className="row three">
        <label className="field"><span className="lbl">Tanita BCM reading</span>
          <select value={rid} onChange={(e) => setRid(e.target.value)} disabled={busy}>
            <option value="">no reading (scan only)</option>
            {list.map((r) => <option key={r.id} value={r.id}>{r.date} · {r.weight_kg} kg · {r.body_fat_pct} % fat</option>)}
          </select>
        </label>
        <label className="field"><span className="lbl">Subject ID</span>
          <input value={subject} onChange={(e) => setSubject(e.target.value)} maxLength={40} disabled={busy} /></label>
        <label className="field"><span className="lbl">Scan date</span>
          <input type="date" value={date} onChange={(e) => setDate(e.target.value)} disabled={busy} /></label>
      </div>
      {!list.length && <p className="muted small">No BCM readings yet: add one under “Tanita BCM”.</p>}
      <div className="btns"><button className="primary" disabled={busy} onClick={make}>{busy ? "Making report…" : "Make report"}</button></div>
      {err && <p className="bad">{err}</p>}
      {made?.data?.pairing && !made.data.pairing.same_session && (
        <p className="warn-text">The BCM reading is not from the scan date; the report says so.</p>
      )}
      {d.reports.length > 0 && (
        <>
          <h3>Reports</h3>
          <ul className="links">
            {[...d.reports].reverse().map((n) => (
              <li key={n}><a href={api.reportUrl(id, n)} target="_blank" rel="noreferrer">{stampOf(n)}</a></li>
            ))}
          </ul>
        </>
      )}
    </>
  );
}

function Checks({ d }) {
  const fc = d.fit_check || {};
  const res = fc.residual_scan_to_body_mm;
  const head = fc.heading;
  const ext = fc.extent_check_mm;
  const warn = (d.stage5?.checks || []).filter((c) => c.status !== "pass");
  return (
    <table className="measure-table">
      <tbody>
        <tr><td>Body cloud (stage 5)</td><td><span className={`pill ${d.stage5?.status === "pass" ? "ok" : "warn"}`}>{d.stage5?.status || "–"}</span>
          {warn.length > 0 && <ul className="flags">{warn.map((c) => <li key={c.name}>{c.name}: {c.value} (limit {c.threshold}) · {c.message}</li>)}</ul>}</td></tr>
        {d.stage5?.split_half && <tr><td>Doubled surfaces (split-half P95)</td><td>{d.stage5.split_half.p95_mm ?? JSON.stringify(d.stage5.split_half)} mm</td></tr>}
        {res && <tr><td>Scan-to-body distance</td><td>median {res.median} mm · P95 {res.p95} mm</td></tr>}
        {head && <tr><td>Facing direction</td><td>{head.source}{head.fitted_front_off_face_deg != null && ` · ${head.fitted_front_off_face_deg}° from the face direction`}</td></tr>}
        {ext && <tr><td>Body extent vs scan</td><td>{Object.entries(ext).map(([k, v]) => `${pretty(k)} ${v} mm`).join(" · ")}</td></tr>}
        {fc.scale != null && <tr><td>Body model scale</td><td>{fc.scale}</td></tr>}
        {fc.phenotype_note && <tr><td>Note</td><td className="muted">{fc.phenotype_note}</td></tr>}
      </tbody>
    </table>
  );
}

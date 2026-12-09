// DIGITAL TRACK web app (plan 2026-12-07): LiDAR iPad body scan next to the Tanita BCM.
// Flow: upload a Stray Scanner .zip -> scan job (stages 2-7) -> results -> report with one BCM reading (stage 8).
import { useCallback, useEffect, useState } from "react";
import { api, formatBytes, formatUtc } from "./api.js";
import CaptureGuide from "./CaptureGuide.jsx";
import NewScan from "./NewScan.jsx";
import ReadingsPanel from "./ReadingsPanel.jsx";
import { ScanDetail, ScanList } from "./ScanResults.jsx";
import { BrandMark, SectionHead, ThemeSwitch } from "./ui.jsx";

const TABS = [["scans", "Scans"], ["new", "New scan"], ["bcm", "Tanita BCM"], ["uploads", "Recordings"]];

export default function App() {
  const [tab, setTab] = useState("scans");
  const [health, setHealth] = useState(null);
  const [scans, setScans] = useState([]);
  // the open scan lives in the address (#scan=<id>) so a reload or a bookmark opens the same scan
  const [open, setOpenState] = useState(() => new URLSearchParams(window.location.hash.slice(1)).get("scan"));
  const setOpen = useCallback((id) => {
    setOpenState(id);
    window.history.replaceState(null, "", id ? `#scan=${encodeURIComponent(id)}` : window.location.pathname);
  }, []);
  const [readings, setReadings] = useState({ readings: [] });
  const [err, setErr] = useState("");

  const loadScans = useCallback(() => api.scans().then(setScans, (e) => setErr(e.message)), []);
  const loadReadings = useCallback(() => api.readings().then(setReadings, (e) => setErr(e.message)), []);

  useEffect(() => {
    api.health().then(setHealth, () => setHealth(false));
    loadScans();
    loadReadings();
  }, [loadScans, loadReadings]);

  const openScan = (id) => { setOpen(id); setTab("scans"); };

  return (
    <>
      <header className="appbar">
        <div className="appbar-inner">
          <div className="brand"><BrandMark />DIGITAL TRACK</div>
          <nav className="tabs">
            {TABS.map(([id, label]) => (
              <button key={id} className={tab === id ? "on" : ""} onClick={() => setTab(id)}>{label}</button>
            ))}
          </nav>
          <div className={`conn ${health ? "up" : health === false ? "down" : ""}`}>
            <i />{health ? `API ${health.version}` : health === false ? "API offline (dt serve)" : "connecting"}
          </div>
          <ThemeSwitch />
        </div>
      </header>

      <main className="page">
        {err && <div className="banner bad"><strong>Error:</strong> {err}</div>}

        {tab === "scans" && (
          <div className="stack">
            <section className="card">
              <SectionHead title="Body scans" desc="Fitted 3D body, girths, segment volumes and posture per recording. Click a row to open it."
                actions={<button onClick={loadScans}>Refresh</button>} />
              <ScanList scans={scans} onOpen={setOpen} selected={open} />
            </section>
            {open && <ScanDetail key={open} id={open} readings={readings} onChanged={loadScans} />}
          </div>
        )}

        {tab === "new" && (
          <div className="stack">
            <CaptureGuide />
            <NewScan onDone={(id) => { loadScans().then(() => openScan(id)); }} />
            <Jobs />
          </div>
        )}

        {tab === "bcm" && <ReadingsPanel data={readings} onChange={loadReadings} />}

        {tab === "uploads" && <Uploads onDeleted={loadScans} />}
      </main>
    </>
  );
}

function Jobs() {
  const [jobs, setJobs] = useState([]);
  useEffect(() => { api.jobs().then(setJobs, () => {}); }, []);
  if (!jobs.length) return null;
  return (
    <section className="card">
      <SectionHead title="Recent scan jobs" />
      <div className="table-wrap">
        <table className="rtable">
          <thead><tr><th>Started (UTC)</th><th>Subject</th><th>Status</th><th>Detail</th></tr></thead>
          <tbody>
            {jobs.slice(0, 10).map((j) => (
              <tr key={j.id}>
                <td>{formatUtc(j.created)}</td><td>{j.subject_id || "–"}</td>
                <td><span className={`pill ${j.status === "done" ? "ok" : j.status === "failed" ? "bad" : "warn"}`}>{j.status}</span></td>
                <td className="muted">{j.error || (j.progress?.length ? j.progress[j.progress.length - 1].replace(/^\S+ /, "") : "")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Uploads({ onDeleted }) {
  const [ups, setUps] = useState(null);
  const [err, setErr] = useState("");
  const load = () => api.uploads().then(setUps, (e) => setErr(e.message));
  useEffect(() => { load(); }, []);
  const del = async (u) => {
    if (!window.confirm(`Delete recording "${u.label}" and all scan results made from it? This cannot be undone.`)) return;
    try { await api.deleteUpload(u.id); await load(); onDeleted(); } catch (e) { setErr(e.message); }
  };
  return (
    <section className="card">
      <SectionHead title="Uploaded recordings"
        desc="Raw Stray Scanner zips, stored unchanged on this computer. Scan data is personal data: delete what is no longer needed." />
      {err && <p className="bad">{err}</p>}
      {ups && !ups.length && <p className="empty">Nothing uploaded yet.</p>}
      {ups?.length > 0 && (
        <div className="table-wrap">
          <table className="rtable">
            <thead><tr><th>Uploaded (UTC)</th><th>Label</th><th>Files</th><th>Size</th><th>Status</th><th /></tr></thead>
            <tbody>
              {ups.map((u) => (
                <tr key={u.id}>
                  <td>{formatUtc(u.finalized_utc || u.created_utc)}</td><td>{u.label}</td>
                  <td>{u.file_count}</td><td>{formatBytes(u.total_bytes)}</td><td>{u.status}</td>
                  <td>{u.status === "complete"
                    ? <button className="linkish" onClick={() => del(u)}>Delete</button>
                    : <button className="linkish" onClick={() => api.discard(u.id).then(load)}>Discard</button>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

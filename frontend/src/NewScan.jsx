// Step 1-2: upload one Stray Scanner .zip, then run the scan job (stages 2-8) and follow its progress.
import { useEffect, useRef, useState } from "react";
import { api, formatBytes } from "./api.js";
import { SectionHead, UploadIcon } from "./ui.jsx";

const ID_RE = /^[A-Za-z0-9_-]*$/;

export default function NewScan({ onDone }) {
  const [file, setFile] = useState(null);
  const [f, setF] = useState({ subject_id: "", label: "", device_model: "", notes: "", consent: false });
  const [over, setOver] = useState(false);
  const [sent, setSent] = useState(0);
  const [phase, setPhase] = useState("idle"); // idle | uploading | queued | running | done | failed
  const [job, setJob] = useState(null);
  const [err, setErr] = useState("");
  const timer = useRef(0);
  useEffect(() => () => clearTimeout(timer.current), []);

  const busy = phase === "uploading" || phase === "queued" || phase === "running";
  const errs = [];
  if (!file) errs.push("Choose the Stray Scanner export (.zip).");
  else if (!/\.zip$/i.test(file.name)) errs.push("The file must be a .zip exported from Stray Scanner.");
  if (!f.subject_id) errs.push("Enter a subject ID (a pseudonymous code, never a name).");
  else if (!ID_RE.test(f.subject_id)) errs.push("Subject ID: letters, digits, - or _ only.");
  if (!f.consent) errs.push("Confirm consent for this recording.");

  const poll = (id) => {
    timer.current = setTimeout(async () => {
      try {
        const j = await api.job(id);
        setJob(j);
        setPhase(j.status);
        if (j.status === "done") onDone?.(j.scan_id);
        else if (j.status !== "failed") poll(id);
      } catch (e) {
        setErr(e.message);
        poll(id);
      }
    }, 2000);
  };

  const start = async () => {
    setErr(""); setJob(null); setSent(0); setPhase("uploading");
    let id = null;
    try {
      ({ id } = await api.createUpload({
        label: f.label.trim() || `Body scan ${new Date().toISOString().slice(0, 10)}`,
        contains_person: true, consent_confirmed: f.consent, subject_id: f.subject_id,
        device_model: f.device_model, capture_app: "Stray Scanner", notes: f.notes,
      }));
      await api.putFile(id, file.name, file, setSent);
      await api.finalize(id, [{ path: file.name, size: file.size }]);
    } catch (e) {
      if (id) api.discard(id).catch(() => {});
      setErr(`Upload failed: ${e.message}`); setPhase("failed");
      return;
    }
    try {
      const j = await api.startScan(id, f.subject_id);
      setJob(j); setPhase(j.status);
      if (j.status === "done") onDone?.(j.scan_id);
      else if (j.status !== "failed") poll(j.id);
    } catch (e) {
      setErr(`Could not start the scan: ${e.message}`); setPhase("failed");
    }
  };

  const set = (k) => (e) => setF({ ...f, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value });
  const pct = file ? Math.round((100 * sent) / file.size) : 0;

  return (
    <section className="card">
      <SectionHead step="New scan" title="Upload a Stray Scanner recording"
        desc="One person, one 360° turn, exported from Stray Scanner as a .zip. The zip is stored unchanged on this computer; processing works on a copy." />

      <label className={`drop ${over ? "over" : ""} ${busy ? "off" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); if (!busy && e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); }}>
        <span className="drop-icon"><UploadIcon /></span>
        <span className="drop-title">{file ? file.name : "Drop the .zip here or click to choose"}</span>
        <span className="drop-sub">{file ? formatBytes(file.size) : "Stray Scanner → Export → zip"}</span>
        <input type="file" accept=".zip" hidden disabled={busy} onChange={(e) => setFile(e.target.files?.[0] || null)} />
      </label>

      <div className="row three" style={{ marginTop: 16 }}>
        <Field label="Subject ID" hint="pseudonymous code, e.g. P01">
          <input value={f.subject_id} onChange={set("subject_id")} maxLength={40} disabled={busy} />
        </Field>
        <Field label="Label" hint="optional, no names">
          <input value={f.label} onChange={set("label")} maxLength={80} placeholder="e.g. A-pose, take 1" disabled={busy} />
        </Field>
        <Field label="iPad model" hint="optional">
          <input value={f.device_model} onChange={set("device_model")} disabled={busy} />
        </Field>
      </div>
      <Field label="Notes" hint="optional: clothing, lighting, anything unusual">
        <textarea rows={2} value={f.notes} onChange={set("notes")} disabled={busy} />
      </Field>
      <label className="confirm">
        <input type="checkbox" checked={f.consent} onChange={set("consent")} disabled={busy} />
        <span>Consent for this recording was obtained under the clinic's process.</span>
      </label>

      <div className="btns" style={{ marginTop: 14 }}>
        <button className="primary" disabled={busy || errs.length > 0} onClick={start}>Upload and process</button>
      </div>
      {!busy && file && errs.length > 0 && <ul className="errors">{errs.map((e) => <li key={e}>{e}</li>)}</ul>}

      {phase !== "idle" && (
        <div className={`progress ${phase === "done" ? "complete" : phase === "failed" ? "error" : ""}`}>
          <div className="summary">
            <strong>{phase === "uploading" ? `Uploading ${pct} %` : phase === "queued" ? "Waiting in the queue"
              : phase === "running" ? "Processing (a few minutes)" : phase === "done" ? "Done" : "Failed"}</strong>
            {phase === "running" && <span>frames → body cloud → Anny fit → measurements</span>}
          </div>
          <div className="bar"><div style={{ width: phase === "uploading" ? `${pct}%` : phase === "done" || phase === "failed" ? "100%" : "60%" }} /></div>
          {job?.progress?.length > 0 && (
            <pre className="log">{job.progress.slice(-8).map((l) => l.replace(/^\S+ /, "")).join("\n")}</pre>
          )}
          {job?.error && <p className="bad">{job.error}</p>}
        </div>
      )}
      {err && <p className="bad">{err}</p>}
    </section>
  );
}

function Field({ label, hint, children }) {
  return (
    <label className="field">
      <span className="lbl">{label}{hint && <small className="muted"> · {hint}</small>}</span>
      {children}
    </label>
  );
}

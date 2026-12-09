// Thin client for the FastAPI backend (/api). Uploads stream each File as the raw request body.

async function json(res) {
  if (res.ok) return res.status === 204 ? null : res.json();
  let detail = `${res.status} ${res.statusText}`;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") detail = body.detail;
    else if (Array.isArray(body.detail))
      detail = body.detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
  } catch {
    /* keep status text */
  }
  throw new Error(detail);
}

const send = (method, url, body) =>
  fetch(url, { method, headers: { "Content-Type": "application/json" }, body: body ? JSON.stringify(body) : undefined }).then(json);
const get = (url) => fetch(url).then(json);
const enc = encodeURIComponent;

export const api = {
  health: () => get("/api/health"),

  // uploads (Stray Scanner .zip)
  uploads: () => get("/api/uploads"),
  createUpload: (meta) => send("POST", "/api/uploads", meta),
  finalize: (id, files) => send("POST", `/api/uploads/${id}/finalize`, { files }),
  discard: (id) => send("DELETE", `/api/uploads/${id}`),
  // finalized upload + every scan result made from it; the page confirms first
  deleteUpload: (id) => send("DELETE", `/api/uploads/${id}?permanently=true`),

  // scan jobs (stages 2-8) and results
  startScan: (uploadId, subjectId) => send("POST", "/api/scans", { upload_id: uploadId, subject_id: subjectId || "" }),
  jobs: () => get("/api/scans/jobs"),
  job: (id) => get(`/api/scans/jobs/${id}`),
  scans: () => get("/api/scans"),
  scan: (id) => get(`/api/scans/${enc(id)}`),
  avatarUrl: (id) => `/api/scans/${enc(id)}/avatar.ply`,
  avatarColourUrl: (id) => `/api/scans/${enc(id)}/avatar_colour.ply`,
  display: (id) => get(`/api/scans/${enc(id)}/display.json`),
  avatarTexturedUrl: (id) => `/api/scans/${enc(id)}/avatar_textured.glb`,
  texture: (id) => get(`/api/scans/${enc(id)}/texture.json`),
  // the fitted body in one standard A-pose (display): same vertices order, colours and texture
  standard: (id) => get(`/api/scans/${enc(id)}/standard.json`),
  avatarAposeColourUrl: (id) => `/api/scans/${enc(id)}/avatar_apose_colour.ply`,
  avatarAposeTexturedUrl: (id) => `/api/scans/${enc(id)}/avatar_apose_textured.glb`,
  reportUrl: (id, name) => `/api/scans/${enc(id)}/report/${name}/report.html`,
  makeReport: (id, body) => send("POST", `/api/scans/${enc(id)}/report`, body),

  // Tanita BCM readings
  readings: () => get("/api/readings"),
  addReading: (r) => send("POST", "/api/readings", r),
  importReadings: (text) => send("POST", "/api/readings/import", { text }),
  deleteReading: (id) => send("DELETE", `/api/readings/${id}`),
  putProfile: (p) => send("PUT", "/api/readings/profile", p),
  putTarget: (t) => send("PUT", "/api/readings/target", t),
  deleteTarget: () => send("DELETE", "/api/readings/target"),

  // XHR (not fetch) so upload progress is observable.
  putFile(id, path, file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("PUT", `/api/uploads/${id}/files?path=${enc(path)}`);
      xhr.setRequestHeader("Content-Type", "application/octet-stream");
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded);
      xhr.onload = () => {
        let body = null;
        try {
          body = JSON.parse(xhr.responseText);
        } catch {
          /* ignore */
        }
        if (xhr.status === 200) resolve(body);
        else reject(new Error((body && body.detail) || `${xhr.status} ${xhr.statusText}`));
      };
      xhr.onerror = () => reject(new Error("network error (is `dt serve` running?)"));
      xhr.send(file);
    });
  },
};

export function formatBytes(n) {
  if (n == null) return "";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) (n /= 1024), i++;
  return `${n.toFixed(i ? 1 : 0)} ${u[i]}`;
}

// "2026-11-25T12:25:59Z" -> "2026-11-25 12:25:59" (the table header says UTC).
export const formatUtc = (s) => (s ? s.replace("T", " ").replace("Z", "") : "–");
// "run_20261207T104446Z" / "fit_20261208T084948Z" -> "2026-12-08 08:49 UTC"
export const stampOf = (name) => {
  const m = /(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})/.exec(name || "");
  return m ? `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]} UTC` : name || "–";
};

// Body avatar viewer: the scanned person's fitted body, turning 360°, in two poses and two looks.
// Poses: "Standard A-pose" (default: the fitted body shape in one fixed A-pose, the same for every scan, so visits
// compare) or "As scanned" (the pose the person actually stood in). Same shape, colours and texture in both.
// Looks:
//  - "As scanned": colours taken from the scan's own RGB (the clothes the person wore), on the fitted body shape.
//  - "Segment fat": body parts coloured by the Tanita BCM segment category, with the BCM values as callouts.
// Shape comes from the scan fit; every composition number comes from a BCM reading (or DEMO readings, labelled).
// Nothing here computes body composition from the shape.
// Segment fat look: the body wears a standard outfit (male: T-shirt + shorts, female: racerback tank + shorts), drawn
// as thin semi-transparent shells over the body (garments/). Display only: the body mesh is never changed.
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { api } from "./api.js";
import { CATEGORIES, formatDate } from "./bcmFields.js";
import { DEMO_NOTE, DEMO_READINGS } from "./demoReadings.js";
import GARMENT_DOC from "./garments/anny_garments.json";
import { decodeGarmentRegions, outfitForSex } from "./garments/outfits.js";
import { buildOutfitShell, weldedNormals } from "./garments/shell.js";

const GARMENTS = decodeGarmentRegions(GARMENT_DOC);

const CAT_COLOUR = { under: "#6c9fe6", standard: "#5cc8a3", upper: "#e2c35c", over: "#e89a45" };
const NO_CAT = "#9fc3d6";
const HEAD = "#e4e8ee";
const LABEL = { left_arm: "Left arm", right_arm: "Right arm", trunk: "Trunk", left_leg: "Left leg", right_leg: "Right leg" };
const SEGS = Object.keys(LABEL);
const VIEWS = { Front: 0, Side: 90, Back: 180 };

export default function BodyAvatar({ scanId, readings, heightCm, sex }) {
  const host = useRef(null);
  const overlay = useRef(null);
  const st = useRef({});
  const [msg, setMsg] = useState("Loading avatar…");
  // optional start state from the address: #scan=<id>&look=fat&demo=1
  const hashParams = new URLSearchParams(window.location.hash.slice(1));
  const [look, setLook] = useState(hashParams.get("look") === "fat" ? "fat" : "scan");
  const [pose, setPose] = useState(hashParams.get("pose") === "scanned" ? "scanned" : "standard");
  const [poseNote, setPoseNote] = useState("");
  const [spin, setSpin] = useState(hashParams.get("spin") !== "0");
  const [demo, setDemo] = useState(hashParams.get("demo") === "1");
  const [anchors, setAnchors] = useState({});
  const [coverage, setCoverage] = useState(null);
  const profileOutfit = outfitForSex(sex);
  const [outfit, setOutfit] = useState(hashParams.get("outfit") === "female" ? "female"
    : hashParams.get("outfit") === "male" ? "male" : profileOutfit.outfit);
  useEffect(() => { if (!hashParams.get("outfit")) setOutfit(outfitForSex(sex).outfit); }, [sex]);
  const [outfitOk, setOutfitOk] = useState(true);

  const list = useMemo(() => {
    const src = demo ? DEMO_READINGS : (readings || []);
    return [...src].sort((a, b) => a.date.localeCompare(b.date));
  }, [demo, readings]);
  const [idx, setIdx] = useState(0);
  useEffect(() => setIdx(Math.max(0, list.length - 1)), [list]);
  const cur = list[idx];
  const first = list[0];

  // --- scene (once per scan) -------------------------------------------------------------------------------------
  useEffect(() => {
    const el = host.current;
    if (!el) return undefined;
    const H = 560;
    const w = el.clientWidth || 600;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(w, H);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.25; // dark clothing otherwise reads almost black
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(28, w / H, 0.05, 50);
    camera.up.set(0, 0, 1);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa3b0, 1.5));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.radius = 6;
    Object.assign(key.shadow.camera, { left: -1.5, right: 1.5, top: 1.5, bottom: -1.5, near: 0.1, far: 10 });
    scene.add(key, key.target);
    const rim = new THREE.DirectionalLight(0xdfe9ff, 0.8);
    scene.add(rim);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.minDistance = 1.5;
    controls.maxDistance = 8;
    controls.autoRotateSpeed = 1.6; // ~37 s per turn
    st.current = { renderer, scene, camera, controls, el };

    let alive = true;
    const std = pose === "standard";
    const glbUrl = std ? api.avatarAposeTexturedUrl(scanId) : api.avatarTexturedUrl(scanId);
    const plyUrl = std ? api.avatarAposeColourUrl(scanId) : api.avatarColourUrl(scanId);
    // preferred: texture baked from the full-resolution RGB keyframes; fallback: per-vertex colours (fused cloud)
    const textured = () => Promise.all([
      new Promise((res, rej) => new GLTFLoader().load(glbUrl, res, undefined, rej)),
      api.texture(scanId),
    ]).then(([gltf, tex]) => {
      let m = null;
      gltf.scene.updateMatrixWorld(true);
      gltf.scene.traverse((o) => { if (o.isMesh && !m) m = o; });
      const geo = m.geometry.clone().applyMatrix4(m.matrixWorld);
      const scanMat = m.material;
      scanMat.roughness = 0.65; scanMat.metalness = 0;
      return { geo, scanMat, scanCol: null, vertexPart: tex.vertex_part, source: { kind: "texture", ...tex } };
    });
    const perVertex = () => new Promise((res, rej) => new PLYLoader().load(plyUrl, res, undefined, rej))
      .then((geo) => {
        const scanCol = geo.getAttribute("color").clone();
        for (let i = 0; i < scanCol.count; i++) { // scan colours are sRGB from the camera
          const col = new THREE.Color().setRGB(scanCol.getX(i), scanCol.getY(i), scanCol.getZ(i), THREE.SRGBColorSpace);
          scanCol.setXYZ(i, col.r, col.g, col.b);
        }
        geo.setAttribute("color", scanCol.clone());
        return { geo, scanCol, scanMat: new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0 }),
          vertexPart: null, source: { kind: "vertex" } };
      });
    Promise.all([api.display(scanId), textured().catch(() => perVertex()),
      std ? api.standard(scanId) : Promise.resolve(null)]).then(([disp, av, sd]) => {
      if (!alive) return;
      if (sd) disp = { ...disp, front_xy: sd.front_xy };
      setPoseNote(sd ? `standard A-pose: arms ${sd.achieved.arm_angle_left_deg}° out, feet ${sd.achieved.feet_apart_cm} cm apart` : "pose as scanned");
      const { geo, scanMat, scanCol } = av;
      const vertexPart = av.vertexPart || disp.vertex_part;
      geo.computeVertexNormals();
      geo.computeBoundingBox();
      const b = geo.boundingBox;
      const c = new THREE.Vector3();
      b.getCenter(c);
      const h = b.max.z - b.min.z || 1.7;
      const fatMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0 });
      const mesh = new THREE.Mesh(geo, scanMat);
      mesh.castShadow = true;
      scene.add(mesh);

      // plinth (generic scale platform) + soft floor shadow
      // centred under the feet (lowest 8 cm), not the body box, which arms can shift
      const pa = geo.attributes.position, fb = new THREE.Box3();
      for (let i = 0; i < pa.count; i++)
        if (pa.getZ(i) < b.min.z + 0.08) fb.expandByPoint(new THREE.Vector3(pa.getX(i), pa.getY(i), 0));
      const fc = fb.isEmpty() ? c.clone() : fb.getCenter(new THREE.Vector3());
      const fs = fb.isEmpty() ? new THREE.Vector3() : fb.getSize(new THREE.Vector3());
      const side = Math.max(0.42, fs.x + 0.1, fs.y + 0.1);
      const plinth = new THREE.Mesh(new THREE.BoxGeometry(side, side, 0.05),
        new THREE.MeshStandardMaterial({ color: 0xf4f6f9, roughness: 0.35 }));
      plinth.position.set(fc.x, fc.y, -0.025);
      plinth.receiveShadow = true;
      scene.add(plinth);
      const floor = new THREE.Mesh(new THREE.CircleGeometry(1.4, 64), new THREE.ShadowMaterial({ opacity: 0.18 }));
      floor.position.set(c.x, c.y, -0.05);
      floor.receiveShadow = true;
      scene.add(floor);

      // part anchors (centroid of each part's vertices) for the callouts
      const pos = geo.getAttribute("position");
      const sums = {};
      vertexPart.forEach((p, i) => {
        const name = disp.parts[p];
        const s = (sums[name] ||= [0, 0, 0, 0]);
        s[0] += pos.getX(i); s[1] += pos.getY(i); s[2] += pos.getZ(i); s[3]++;
      });
      const anchor = {};
      for (const [k, s] of Object.entries(sums)) anchor[k] = new THREE.Vector3(s[0] / s[3], s[1] / s[3], s[2] / s[3]);
      // arms: a point on the upper arm reads better than the whole-arm centroid
      for (const k of ["left_arm", "right_arm"]) if (anchor[k] && anchor.trunk) anchor[k].lerp(anchor.trunk, 0.35);

      // standard outfits: built once per mesh, shown in the Segment fat look; switching only toggles visibility
      const shells = {};
      const normals = weldedNormals(geo);
      for (const name of Object.keys(GARMENTS.outfits)) {
        const shell = buildOutfitShell(geo, GARMENTS, name, { normals });
        if (shell) { shell.visible = false; scene.add(shell); shells[name] = shell; }
      }
      setOutfitOk(Object.keys(shells).length > 0);

      const front = new THREE.Vector3(disp.front_xy[0], disp.front_xy[1], 0).normalize();
      Object.assign(st.current, { mesh, geo, scanCol, scanMat, fatMat, vertexPart, disp, centre: c, h, front, anchor, shells });
      controls.target.copy(c);
      setView(VIEWS[hashParams.get("view")] ?? 0);
      key.position.copy(c).add(front.clone().multiplyScalar(2).add(new THREE.Vector3(0.8, 0.8, 3)));
      key.target.position.copy(c);
      rim.position.copy(c).add(front.clone().multiplyScalar(-2).add(new THREE.Vector3(0, 0, 2)));
      setCoverage(av.source.kind === "texture"
        ? { kind: "texture", seen: av.source.seen_fraction, keyframes: av.source.keyframes_used }
        : { kind: "vertex", ...disp.colour_coverage });
      setMsg("");
      st.current.applyLook?.();
    }).catch((e) => {
      if (!alive) return;
      if (std) { setPose("scanned"); setPoseNote("standard A-pose not available for this scan; showing the pose as scanned"); }
      else setMsg(`Avatar could not be loaded: ${e.message || e}`);
    });

    let raf = 0;
    const v = new THREE.Vector3();
    const tick = () => {
      controls.update();
      renderer.render(scene, camera);
      const s = st.current;
      if (s.anchor && overlay.current) {
        const cw = renderer.domElement.clientWidth;
        const out = {};
        for (const [k, p] of Object.entries(s.anchor)) {
          v.copy(p).project(camera);
          // facing the camera? (anchor side vs view direction, rough)
          out[k] = { x: (v.x * 0.5 + 0.5) * cw, y: (-v.y * 0.5 + 0.5) * H };
        }
        s.lastAnchors = out;
      }
      raf = requestAnimationFrame(tick);
    };
    tick();
    const ival = setInterval(() => st.current.lastAnchors && setAnchors(st.current.lastAnchors), 50);
    const onResize = () => {
      const nw = el.clientWidth || w;
      renderer.setSize(nw, H);
      camera.aspect = nw / H;
      camera.updateProjectionMatrix();
    };
    window.addEventListener("resize", onResize);
    return () => {
      alive = false;
      clearInterval(ival);
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
      controls.dispose();
      renderer.dispose();
      scene.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
      el.removeChild(renderer.domElement);
      st.current = {};
    };
  }, [scanId, pose]);

  function setView(deg) {
    const s = st.current;
    if (!s.front) return;
    const dir = s.front.clone().applyAxisAngle(new THREE.Vector3(0, 0, 1), THREE.MathUtils.degToRad(deg));
    s.camera.position.copy(s.centre).add(dir.multiplyScalar(s.h * 2.5)).add(new THREE.Vector3(0, 0, s.h * 0.08));
    s.controls.update();
  }

  // --- look (scan colours vs segment fat) ------------------------------------------------------------------------
  useEffect(() => {
    const s = st.current;
    s.applyLook = () => {
      const { geo, mesh, scanCol, scanMat, fatMat, vertexPart, disp } = st.current;
      if (!geo) return;
      if (look === "scan") {
        if (scanCol) geo.setAttribute("color", scanCol.clone());
        mesh.material = scanMat;
      } else {
        const col = {};
        for (const k of disp.parts) {
          const cat = cur?.segments?.[k]?.category;
          col[k] = new THREE.Color(k === "head" ? HEAD : (CAT_COLOUR[cat] || NO_CAT));
        }
        const a = new THREE.Float32BufferAttribute(new Float32Array(vertexPart.length * 3), 3);
        vertexPart.forEach((p, i) => { const c = col[disp.parts[p]]; a.setXYZ(i, c.r, c.g, c.b); });
        geo.setAttribute("color", a);
        mesh.material = fatMat;
      }
    };
    s.applyLook();
  }, [look, cur]);

  useEffect(() => { if (st.current.controls) st.current.controls.autoRotate = spin; }, [spin, msg]);
  useEffect(() => {
    for (const [name, shell] of Object.entries(st.current.shells || {})) shell.visible = look === "fat" && name === outfit;
  }, [look, outfit, msg]);

  const showCallouts = look === "fat" && cur?.segments;
  const H = 560;
  const cw = host.current?.clientWidth || 600;
  const slots = useMemo(() => {
    // left column: anchors left of centre, right column: the others; each sorted by height
    const items = SEGS.filter((k) => anchors[k]).map((k) => ({ k, ...anchors[k] }));
    const L = items.filter((i) => i.x < cw / 2).sort((a, b) => a.y - b.y);
    const R = items.filter((i) => i.x >= cw / 2).sort((a, b) => a.y - b.y);
    const place = (col, side) => col.map((i, n) => ({ ...i, side, ly: Math.max(30, Math.min(H - 90, i.y - 30 + n * 4)) }));
    const all = [...place(L, "l"), ...place(R, "r")];
    for (const side of ["l", "r"]) { // keep boxes apart
      const c = all.filter((i) => i.side === side).sort((a, b) => a.ly - b.ly);
      for (let n = 1; n < c.length; n++) c[n].ly = Math.max(c[n].ly, c[n - 1].ly + 88); // box height ~78 px + gap
      // then pull up from the bottom so no box runs past the stage or over the caption line
      const bottom = H - 120;
      for (let n = c.length - 1; n >= 0; n--)
        c[n].ly = Math.min(c[n].ly, n === c.length - 1 ? bottom : c[n + 1].ly - 88);
    }
    return all;
  }, [anchors, cw]);

  const delta = (k, unit, good) => {
    if (!cur || !first || cur === first) return null;
    const d = +(cur[k] - first[k]).toFixed(1);
    const cls = d === 0 ? "" : (d < 0) === (good === "down") ? "ok" : "bad";
    return <span className={`av-chip-delta ${cls}`}>{d > 0 ? "+" : ""}{d}{unit}</span>;
  };

  return (
    <div className="av-avatar-card">
      <div className="av-avatar-bar">
        <div className="av-seg-toggle">
          <button className={pose === "standard" ? "on" : ""} onClick={() => setPose("standard")}>Standard A-pose</button>
          <button className={pose === "scanned" ? "on" : ""} onClick={() => setPose("scanned")}>Pose as scanned</button>
        </div>
        <div className="av-seg-toggle">
          <button className={look === "scan" ? "on" : ""} onClick={() => setLook("scan")}>As scanned</button>
          <button className={look === "fat" ? "on" : ""} onClick={() => setLook("fat")}>Segment fat</button>
        </div>
        <div className="av-seg-toggle">
          {Object.entries(VIEWS).map(([n, d]) => (
            <button key={n} onClick={() => { setSpin(false); setView(d); }}>{n}</button>
          ))}
          <button className={spin ? "on" : ""} onClick={() => setSpin((x) => !x)}>{spin ? "❚❚ 360°" : "▶ 360°"}</button>
        </div>
        {look === "fat" && outfitOk && (
          <div className="av-seg-toggle" title="Standard outfit shown on the avatar (display only)">
            <button className={outfit === "male" ? "on" : ""} onClick={() => setOutfit("male")}>Male</button>
            <button className={outfit === "female" ? "on" : ""} onClick={() => setOutfit("female")}>Female</button>
          </div>
        )}
      </div>

      <div className="av-avatar-stage" style={{ height: H }}>
        <div ref={host} className="av-avatar-canvas" />
        {showCallouts && (
          <div ref={overlay} className="av-avatar-overlay">
            <svg width="100%" height={H}>
              {slots.map((s) => {
                const lx = s.side === "l" ? 196 : cw - 196;
                return <g key={s.k}>
                  <line x1={lx} y1={s.ly + 32} x2={s.x} y2={s.y} className="av-callout-line" />
                  <circle cx={s.x} cy={s.y} r="6" className="av-callout-dot" />
                </g>;
              })}
            </svg>
            {slots.map((s) => {
              const g = cur.segments[s.k];
              return (
                <div key={s.k} className="av-callout" style={{ top: s.ly, [s.side === "l" ? "left" : "right"]: 16 }}>
                  <div className="av-callout-lbl">{LABEL[s.k]}</div>
                  <div className="av-callout-val">{g?.fat_pct ?? "–"}<small> %</small>
                    {g?.category && <i style={{ background: CAT_COLOUR[g.category] }} />}</div>
                </div>
              );
            })}
          </div>
        )}
        {!showCallouts && <div ref={overlay} />}
        {msg && <div className="viewer-msg">{msg}</div>}
        <div className="av-avatar-foot l">drag to turn · scroll to zoom{poseNote && ` · ${poseNote}`}</div>
        <div className="av-avatar-foot r">{heightCm ? `fitted height ${heightCm} cm` : ""}</div>
      </div>

      {look === "fat" && !cur && (
        <p className="muted small">No Tanita BCM readings yet. Add one under “Tanita BCM”, or show the demo readings below.</p>
      )}
      {cur && (
        <>
          {list.length > 1 && (
            <div className="av-timeline">
              <span>{formatDate(first.date)}</span>
              <input type="range" min="0" max={list.length - 1} value={idx} onChange={(e) => setIdx(+e.target.value)} />
              <span>{formatDate(cur.date)}</span>
            </div>
          )}
          <div className="av-chips">
            <span className="av-chip">Weight {list.length > 1 && cur !== first && <>{first.weight_kg} kg → </>}<b>{cur.weight_kg} kg</b>{delta("weight_kg", "", "down")}</span>
            <span className="av-chip">Body fat {list.length > 1 && cur !== first && <>{first.body_fat_pct}% → </>}<b>{cur.body_fat_pct}%</b>{delta("body_fat_pct", "", "down")}</span>
            <span className="av-chip">Muscle {list.length > 1 && cur !== first && <>{first.muscle_kg} kg → </>}<b>{cur.muscle_kg} kg</b>{delta("muscle_kg", "", "up")}</span>
          </div>
        </>
      )}

      {look === "fat" && (
        <div className="av-keybox">
          <b>Colour key</b>
          {CATEGORIES.map((c) => <span key={c.key}><i style={{ background: CAT_COLOUR[c.key] }} />{c.label}</span>)}
          <span><i style={{ background: NO_CAT }} />No category on the reading</span>
          <span className="muted">Segment body fat category as printed by the Tanita BCM. The scan gives the shape only.</span>
          {outfitOk && <span className="muted">Standard {outfit === "female" ? "tank top" : "T-shirt"} and shorts are drawn as a light tint
            for display only{profileOutfit.fromProfile ? "" : "; no sex in the profile, so the male outfit is shown by default"}.</span>}
        </div>
      )}

      <div className="av-keybox demo">
        <label><input type="checkbox" checked={demo} onChange={(e) => setDemo(e.target.checked)} /> Show demo readings</label>
        <span className="av-badge-demo">DEMO</span>
        <span className="muted small">{demo ? DEMO_NOTE : "Uses the real Tanita BCM readings unless switched on."}</span>
      </div>
      {look === "scan" && coverage?.kind === "texture" && (
        <p className="muted small">Texture from the scan's own camera images ({coverage.keyframes} keyframes, full resolution):
          {" "}{Math.round(coverage.seen * 100)} % of the surface seen clearly, the rest from the coarser scan colours.
          The shape is the fitted body; loose clothing is not modelled, and detail blurs where the person moved.
          {pose === "standard" && " Shown in a standard A-pose: the body shape is the person's, the pose is standardised."}</p>
      )}
      {look === "scan" && coverage?.kind === "vertex" && (
        <p className="muted small">Colours from the scan's own point cloud: {Math.round(coverage.from_scan * 100)} % of the body seen directly,
          {" "}{Math.round(coverage.filled_from_neighbours * 100)} % filled from neighbouring areas (texture not available for this scan).
          The shape is the fitted body; loose clothing is not modelled.</p>
      )}
    </div>
  );
}

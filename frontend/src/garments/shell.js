// Garment shells for the body avatar viewer: DISPLAY ONLY, render layer only.
// Each garment is a separate thin layer built from the body mesh's own faces in that region, every vertex pushed
// OFFSET_M outwards along the body's (seam-welded) normal. The body geometry is only read, never written: its
// positions, normals, colours and part labels stay exactly as loaded, so callouts, colours and anything else that
// reads the body are unchanged. Nothing here is saved, exported or sent to the backend.
import * as THREE from "three";

export const OFFSET_M = 0.003; // 3 mm, purely visual

/** Area-weighted vertex normals with vertices at the same position welded (the textured GLB splits UV seams;
 *  unwelded normals would open hairline cracks in the shell along them). Returns Float32Array (3 per vertex). */
export function weldedNormals(geo) {
  const pos = geo.getAttribute("position");
  const index = geo.getIndex();
  const n = pos.count;
  const weld = new Uint32Array(n);
  const seen = new Map();
  for (let i = 0; i < n; i++) {
    const key = `${pos.getX(i)},${pos.getY(i)},${pos.getZ(i)}`;
    let w = seen.get(key);
    if (w === undefined) { w = seen.size; seen.set(key, w); }
    weld[i] = w;
  }
  const acc = new Float64Array(seen.size * 3);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  const faces = index ? index.count / 3 : n / 3;
  for (let f = 0; f < faces; f++) {
    const i0 = index ? index.getX(3 * f) : 3 * f, i1 = index ? index.getX(3 * f + 1) : 3 * f + 1, i2 = index ? index.getX(3 * f + 2) : 3 * f + 2;
    a.fromBufferAttribute(pos, i0); b.fromBufferAttribute(pos, i1); c.fromBufferAttribute(pos, i2);
    c.sub(b); b.sub(a); b.cross(c); // (b - a) x (c - b): face normal scaled by twice the area
    for (const i of [i0, i1, i2]) { const w = 3 * weld[i]; acc[w] += b.x; acc[w + 1] += b.y; acc[w + 2] += b.z; }
  }
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const w = 3 * weld[i];
    const l = Math.hypot(acc[w], acc[w + 1], acc[w + 2]) || 1;
    out[3 * i] = acc[w] / l; out[3 * i + 1] = acc[w + 1] / l; out[3 * i + 2] = acc[w + 2] / l;
  }
  return out;
}

/** Number of triangles of the body geometry (indexed or not). */
export function faceCountOf(geo) {
  const index = geo.getIndex();
  return index ? index.count / 3 : geo.getAttribute("position").count / 3;
}

// Clip a polygon (corners {p: [x,y,z], n: [x,y,z], f}) to the side of the field threshold t: keep f >= t (above)
// or f < t (below). Sutherland-Hodgman against one scalar; new corners are interpolated linearly along the edges.
export function clipPolygon(poly, t, above) {
  const inside = (c) => (above ? c.f >= t : c.f < t);
  const out = [];
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    const ia = inside(a), ib = inside(b);
    if (ia) out.push(a);
    if (ia !== ib) {
      const s = (t - a.f) / (b.f - a.f);
      const lerp = (u, v) => [u[0] + (v[0] - u[0]) * s, u[1] + (v[1] - u[1]) * s, u[2] + (v[2] - u[2]) * s];
      out.push({ p: lerp(a.p, b.p), n: lerp(a.n, b.n), f: t });
    }
  }
  return out;
}

/**
 * Build one THREE.Mesh holding all garments of an outfit as offset shells over `bodyGeo`.
 * regions: decodeGarmentRegions(...); outfit: "male" | "female". Each listed face is clipped where the garment's edge
 * field crosses 0 (garment edge) and bandM (edge trim), so the cut lines are smooth, not stair-stepped along the
 * mesh. Returns null when the body mesh does not have Anny's face count (the face lists would not fit; the viewer
 * then shows no outfit rather than a wrong one).
 */
export function buildOutfitShell(bodyGeo, regions, outfit, { offset = OFFSET_M, normals = null } = {}) {
  if (faceCountOf(bodyGeo) !== regions.faceCount) return null;
  const pos = bodyGeo.getAttribute("position");
  const index = bodyGeo.getIndex();
  const nrm = normals || weldedNormals(bodyGeo);
  const P = [], N = [], C = [];
  const col = new THREE.Color();
  const emit = (poly, colour, alpha) => {
    if (poly.length < 3) return;
    col.set(colour);
    for (let i = 1; i + 1 < poly.length; i++) // triangle fan
      for (const c of [poly[0], poly[i], poly[i + 1]]) {
        const l = Math.hypot(c.n[0], c.n[1], c.n[2]) || 1;
        P.push(c.p[0], c.p[1], c.p[2]); N.push(c.n[0] / l, c.n[1] / l, c.n[2] / l); C.push(col.r, col.g, col.b, alpha);
      }
  };
  for (const g of regions.outfits[outfit]) {
    const { tint } = g;
    g.faces.forEach((f, k) => {
      const tri = [0, 1, 2].map((j) => {
        const i = index ? index.getX(3 * f + j) : 3 * f + j;
        const n = [nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2]];
        return { p: [pos.getX(i) + n[0] * offset, pos.getY(i) + n[1] * offset, pos.getZ(i) + n[2] * offset], n, f: g.corners[3 * k + j] };
      });
      const inside = clipPolygon(tri, 0, true);
      emit(clipPolygon(inside, regions.bandM, false), tint.band, tint.bandAlpha);
      emit(clipPolygon(inside, regions.bandM, true), tint.color, tint.alpha);
    });
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(P, 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(N, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(C, 4));
  geo.computeBoundingSphere();
  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true, transparent: true, depthWrite: false, roughness: 0.72, metalness: 0,
    polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 1; // after the opaque body
  mesh.userData.displayOnly = true;
  return mesh;
}

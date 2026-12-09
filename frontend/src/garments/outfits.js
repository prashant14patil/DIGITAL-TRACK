// Standard outfits for the body avatar viewer: DISPLAY ONLY.
// Which outfit a profile gets, the tints, and decoding/validating the garment face lists (anny_garments.json, made
// by frontend/scripts/make_garments.py from garment_rules.json). Pure functions with no three.js or JSON import, so
// they run under `node --test`. Nothing in the backend or the measurement pipeline reads any of this.

export const OUTFIT_FOR_SEX = Object.freeze({ Male: "male", Female: "female" });
export const DEFAULT_OUTFIT = "male"; // shown when the profile has no sex; the viewer says so

/** Profile sex ("Male" | "Female" | null) -> { outfit, fromProfile }. */
export function outfitForSex(sex) {
  const outfit = OUTFIT_FOR_SEX[sex];
  return outfit ? { outfit, fromProfile: true } : { outfit: DEFAULT_OUTFIT, fromProfile: false };
}

// Semi-transparent tints layered over the segment colour. The shirt is a light pale sage, the shorts a darker, more
// saturated sage, so the garment edges read while the segment colours still show through. band = edge trim colour.
export const TINTS = Object.freeze({
  tee: { color: "#e3ecdc", alpha: 0.42, band: "#f6faf2", bandAlpha: 0.62 },
  tank: { color: "#e3ecdc", alpha: 0.42, band: "#f6faf2", bandAlpha: 0.62 },
  shorts: { color: "#6f9c80", alpha: 0.5, band: "#a9c9b3", bandAlpha: 0.66 },
});

function expand(runs, faceCount, what) {
  if (!Array.isArray(runs)) throw new Error(`${what}: face ranges missing`);
  let n = 0, last = -1;
  for (const r of runs) {
    if (!Array.isArray(r) || r.length !== 2 || !Number.isInteger(r[0]) || !Number.isInteger(r[1]) || r[0] > r[1])
      throw new Error(`${what}: bad range ${JSON.stringify(r)}`);
    if (r[0] <= last) throw new Error(`${what}: ranges not sorted or overlapping at ${r[0]}`);
    if (r[1] >= faceCount) throw new Error(`${what}: face ${r[1]} beyond face_count ${faceCount}`);
    n += r[1] - r[0] + 1; last = r[1];
  }
  const out = new Uint32Array(n);
  let k = 0;
  for (const [s, e] of runs) for (let i = s; i <= e; i++) out[k++] = i;
  return out;
}

/**
 * Validate and decode anny_garments.json ->
 * { faceCount, bandM, outfits: { male: [{ name, faces: Uint32Array, corners: Float32Array (3 per face, metres,
 *   > 0 inside the garment), tint }], ... } }.
 * Throws on anything malformed, so a broken region file fails loudly in the tests instead of drawing wrong lines.
 */
export function decodeGarmentRegions(doc) {
  if (!doc || typeof doc !== "object") throw new Error("garment regions: not an object");
  const faceCount = doc.face_count, unit = doc.field_unit_m, bandM = doc.band_m;
  if (!Number.isInteger(faceCount) || faceCount <= 0) throw new Error("garment regions: face_count missing");
  if (!(unit > 0) || !(bandM > 0)) throw new Error("garment regions: field_unit_m / band_m missing");
  const garments = {};
  for (const [name, g] of Object.entries(doc.garments || {})) {
    if (!TINTS[name]) throw new Error(`garment regions: no tint for garment "${name}"`);
    const faces = expand(g.faces, faceCount, name);
    if (!faces.length) throw new Error(`garment regions: "${name}" has no faces`);
    if (!Array.isArray(g.corners) || g.corners.length !== 3 * faces.length)
      throw new Error(`garment regions: "${name}" needs 3 corner values per face`);
    const corners = Float32Array.from(g.corners, (q) => {
      if (!Number.isInteger(q)) throw new Error(`garment regions: "${name}" corner value ${q} is not an integer`);
      return q * unit;
    });
    for (let k = 0; k < faces.length; k++)
      if (!(corners[3 * k] > 0 || corners[3 * k + 1] > 0 || corners[3 * k + 2] > 0))
        throw new Error(`garment regions: "${name}" face ${faces[k]} listed but entirely outside`);
    garments[name] = { name, faces, corners, tint: TINTS[name] };
  }
  const outfits = {};
  for (const outfit of Object.values(OUTFIT_FOR_SEX)) {
    const names = doc.outfits?.[outfit];
    if (!Array.isArray(names) || !names.length) throw new Error(`garment regions: outfit "${outfit}" missing`);
    // garments of one outfit may share an edge face (shirt hem / shorts waistband) but never cover the same corner
    const inside = new Map();
    outfits[outfit] = names.map((n) => {
      const g = garments[n];
      if (!g) throw new Error(`outfit "${outfit}": unknown garment "${n}"`);
      g.faces.forEach((f, k) => {
        for (let j = 0; j < 3; j++) {
          if (!(g.corners[3 * k + j] > 0)) continue;
          const key = 3 * f + j, other = inside.get(key);
          if (other && other !== n) throw new Error(`outfit "${outfit}": "${other}" and "${n}" overlap at face ${f}`);
          inside.set(key, n);
        }
      });
      return g;
    });
  }
  return { faceCount, bandM, outfits };
}

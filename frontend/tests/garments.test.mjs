// Tests for the avatar viewer's standard outfits (display only). Run: cd frontend; npm test   (node --test, no deps)
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { DEFAULT_OUTFIT, OUTFIT_FOR_SEX, TINTS, decodeGarmentRegions, outfitForSex } from "../src/garments/outfits.js";
import { OFFSET_M, buildOutfitShell, clipPolygon } from "../src/garments/shell.js";

const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf-8"));
const DOC = read("../src/garments/anny_garments.json");
const RULES = read("../src/garments/garment_rules.json");
const ANNY_FACES = 27420; // Anny default topology (fit_state.npz faces; texture.py keeps the face order)

// ---- gender -> outfit -------------------------------------------------------------------------------------------
test("profile sex picks the outfit", () => {
  assert.deepEqual(outfitForSex("Male"), { outfit: "male", fromProfile: true });
  assert.deepEqual(outfitForSex("Female"), { outfit: "female", fromProfile: true });
});

test("no or unknown sex falls back to the default outfit and says it is not from the profile", () => {
  for (const s of [null, undefined, "", "male", "X"])
    assert.deepEqual(outfitForSex(s), { outfit: DEFAULT_OUTFIT, fromProfile: false });
});

test("every outfit in the mapping exists in the rules and the region file", () => {
  for (const o of Object.values(OUTFIT_FOR_SEX)) {
    assert.ok(RULES.outfits[o], `rules lack outfit ${o}`);
    assert.deepEqual(DOC.outfits[o], RULES.outfits[o]);
  }
  assert.deepEqual(DOC.outfits.male, ["tee", "shorts"]);
  assert.deepEqual(DOC.outfits.female, ["tank", "shorts"]);
});

// ---- garment region definitions -----------------------------------------------------------------------------------
test("garment regions load and validate", () => {
  const r = decodeGarmentRegions(DOC);
  assert.equal(r.faceCount, ANNY_FACES);
  assert.equal(r.bandM, RULES.band_m);
  for (const [o, gs] of Object.entries(r.outfits)) {
    assert.deepEqual(gs.map((g) => g.name), RULES.outfits[o]);
    for (const g of gs) {
      assert.ok(g.faces.length > 500, `${g.name}: suspiciously few faces (${g.faces.length})`);
      assert.equal(g.corners.length, 3 * g.faces.length);
      assert.equal(g.tint, TINTS[g.name]);
    }
  }
});

test("region file was regenerated after the last rules edit", () => {
  assert.equal(DOC.rules_version, RULES.version, "re-run frontend/scripts/make_garments.py");
  assert.equal(DOC.band_m, RULES.band_m);
  assert.equal(DOC.field_unit_m, RULES.field_unit_m);
});

test("malformed region files are refused", () => {
  const clone = () => JSON.parse(JSON.stringify(DOC));
  const bad = [
    (d) => { d.face_count = 0; },
    (d) => { d.garments.tee.faces = [[5, 3]]; },
    (d) => { d.garments.tee.faces = [[0, 9], [5, 12]]; d.garments.tee.corners = []; },
    (d) => { d.garments.tee.faces = [[ANNY_FACES, ANNY_FACES]]; },
    (d) => { d.garments.tee.corners.pop(); },
    (d) => { d.garments.tee.corners = d.garments.tee.corners.map(() => -1); },
    (d) => { d.outfits.male = ["tee", "cape"]; },
    (d) => { delete d.outfits.female; },
    (d) => { d.garments.cape = d.garments.tee; },
    (d) => { d.outfits.male = ["tee", "tank"]; }, // two tops on the same skin
  ];
  for (const [i, f] of bad.entries()) {
    const d = clone();
    f(d);
    assert.throws(() => decodeGarmentRegions(d), undefined, `case ${i} was accepted`);
  }
});

// ---- shell geometry -----------------------------------------------------------------------------------------------
function grid(n = 8) { // flat indexed body patch in z = 0, normals +z
  const g = new THREE.PlaneGeometry(1, 1, n, n);
  g.computeVertexNormals();
  return g;
}
function regionsFor(geo, field) { // one "tee" over every face, corner field from a function of position
  const pos = geo.getAttribute("position"), idx = geo.getIndex();
  const F = idx.count / 3, faces = [], corners = [];
  for (let f = 0; f < F; f++) {
    const c = [0, 1, 2].map((j) => field(pos.getX(idx.getX(3 * f + j)), pos.getY(idx.getX(3 * f + j))));
    if (c.some((v) => v > 0)) { faces.push(f); corners.push(...c); }
  }
  const g = { name: "tee", faces: Uint32Array.from(faces), corners: Float32Array.from(corners), tint: TINTS.tee };
  return { faceCount: F, bandM: 0.05, outfits: { male: [g] } };
}

test("shell sits exactly OFFSET_M outside the body and never on or below it", () => {
  const geo = grid();
  const shell = buildOutfitShell(geo, regionsFor(geo, () => 1), "male");
  const p = shell.geometry.getAttribute("position");
  assert.ok(p.count > 0);
  for (let i = 0; i < p.count; i++) assert.ok(Math.abs(p.getZ(i) - OFFSET_M) < 1e-7, `vertex ${i} at z=${p.getZ(i)}`);
  assert.ok(OFFSET_M >= 0.002 && OFFSET_M <= 0.004);
});

test("building the shell leaves the body geometry bit-identical", () => {
  const geo = grid();
  const before = Object.fromEntries(Object.entries(geo.attributes).map(([k, a]) => [k, Array.from(a.array)]));
  const index = Array.from(geo.getIndex().array);
  buildOutfitShell(geo, regionsFor(geo, (x) => x), "male");
  assert.deepEqual(Object.keys(geo.attributes).sort(), Object.keys(before).sort());
  for (const [k, a] of Object.entries(geo.attributes)) assert.deepEqual(Array.from(a.array), before[k], `${k} changed`);
  assert.deepEqual(Array.from(geo.getIndex().array), index);
});

test("garment edge is clipped smoothly at field = 0 (x = 0 here), trim band up to bandM", () => {
  const geo = grid(7); // odd grid: x = 0 runs through triangles, not along edges
  const shell = buildOutfitShell(geo, regionsFor(geo, (x) => x), "male");
  const p = shell.geometry.getAttribute("position"), c = shell.geometry.getAttribute("color");
  let minX = Infinity;
  const band = new THREE.Color(TINTS.tee.band);
  for (let i = 0; i < p.count; i++) {
    minX = Math.min(minX, p.getX(i));
    assert.ok(p.getX(i) >= -1e-7, "shell crosses the garment edge");
    const isBand = Math.abs(c.getX(i) - band.r) < 1e-6 && Math.abs(c.getW(i) - TINTS.tee.bandAlpha) < 1e-6;
    if (p.getX(i) > 0.05 + 1e-6) assert.ok(!isBand, "trim band wider than bandM");
  }
  assert.ok(Math.abs(minX) < 1e-7, `edge at x=${minX}, expected exactly 0`);
});

test("clipPolygon keeps the right side and interpolates the crossing", () => {
  const tri = [{ p: [0, 0, 0], n: [0, 0, 1], f: -1 }, { p: [2, 0, 0], n: [0, 0, 1], f: 1 }, { p: [0, 2, 0], n: [0, 0, 1], f: -1 }];
  const above = clipPolygon(tri, 0, true);
  assert.equal(above.length, 3);
  assert.ok(above.every((c) => c.f >= 0));
  assert.deepEqual(above.map((c) => c.p[0]).sort(), [1, 1, 2]);
  assert.equal(clipPolygon(tri, 0, false).length, 4);
});

test("a mesh that is not Anny's topology gets no outfit", () => {
  const geo = grid();
  assert.equal(buildOutfitShell(geo, { ...regionsFor(geo, () => 1), faceCount: 999 }, "male"), null);
});

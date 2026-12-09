// DEMO Tanita BCM readings for showing the avatar viewer before real BCM data exists.
// These are NOT measurements. They are assumptions chosen to be plausible for the 2026-12-02 scan (ba10116ca4,
// median of 3: fitted height 172.4 cm, waist 90.9 cm, body volume 73.3 L), and they are never saved, never
// sent to the backend and never put in a report. Body composition in the product comes only from the Tanita BCM.
//
// How the latest (2026-12-02) demo values were chosen:
//   body fat 26.1 %  : assumption from the published Relative Fat Mass formula for men, 64 - 20 x height / waist
//                      (Woolcott & Bergman 2018) = 64 - 20 x 172.4 / 90.9. A screening formula, not a measurement.
//   weight 74.9 kg   : scan volume minus ~1.3 L assumed lung air = 72.0 L, times the body density that matches
//                      26.1 % fat under the Siri equation (495 / (26.1 + 450) = 1.040 kg/L).
//   muscle 52.4 kg   : fat-free mass (74.9 x 0.739 = 55.4 kg) minus ~3.0 kg assumed bone mineral.
//   segments         : the usual adult-male pattern on Tanita segmental printouts (trunk above the whole-body value,
//                      arms and legs below it); categories assumed, as a printout would show them.
// Earlier dates are an assumed gentle trend towards the latest values, to show the timeline.
export const DEMO_NOTE = "Demo values: assumptions derived from this scan for illustration, not a Tanita measurement.";

const seg = (la, ra, tr, ll, rl, cats) => ({
  left_arm: { fat_pct: la, category: cats[0] }, right_arm: { fat_pct: ra, category: cats[1] },
  trunk: { fat_pct: tr, category: cats[2] }, left_leg: { fat_pct: ll, category: cats[3] },
  right_leg: { fat_pct: rl, category: cats[4] },
});

export const DEMO_READINGS = [
  { id: "demo-1", date: "2026-06-10", weight_kg: 77.2, body_fat_pct: 28.4, muscle_kg: 52.0,
    segments: seg(24.6, 24.1, 31.5, 25.6, 25.3, ["upper", "upper", "over", "upper", "upper"]) },
  { id: "demo-2", date: "2026-08-12", weight_kg: 76.3, body_fat_pct: 27.6, muscle_kg: 52.1,
    segments: seg(23.9, 23.4, 30.6, 24.9, 24.6, ["upper", "upper", "over", "upper", "upper"]) },
  { id: "demo-3", date: "2026-10-14", weight_kg: 75.6, body_fat_pct: 26.8, muscle_kg: 52.3,
    segments: seg(23.3, 22.8, 29.7, 24.3, 24.0, ["upper", "standard", "over", "upper", "upper"]) },
  { id: "demo-4", date: "2026-12-02", weight_kg: 74.9, body_fat_pct: 26.1, muscle_kg: 52.4,
    segments: seg(22.9, 22.4, 29.0, 23.9, 23.6, ["standard", "standard", "over", "upper", "upper"]) },
].map((r) => ({ ...r, demo: true, note: DEMO_NOTE }));

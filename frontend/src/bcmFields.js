// Tanita BCM reading fields shown in the readings form. Categories are only stored if the person picks one from
// the printout; no standard ranges are loaded or computed here.

export const SEGMENTS = [
  { key: "left_arm", label: "Left arm" },
  { key: "left_leg", label: "Left leg" },
  { key: "right_arm", label: "Right arm" },
  { key: "trunk", label: "Trunk" },
  { key: "right_leg", label: "Right leg" },
];

export const CATEGORIES = [
  { key: "under", label: "Under" },
  { key: "standard", label: "Standard" },
  { key: "upper", label: "Upper standard" },
  { key: "over", label: "Over" },
];

export function formatDate(iso) {
  return new Date(`${iso}T00:00:00`).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

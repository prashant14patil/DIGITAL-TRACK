# Capture protocol: person turning in front of a fixed iPad (protocol_version `capture-0.2-stray`)

Recording app: **Stray Scanner** (RGB video + LiDAR depth + IMU). The iPad stays still; the person turns
themselves once. Not yet validated. Write down anything that differs from these steps in the session notes.

## 1. Set up the room (once per session)

- Plain wall behind the person, nothing moving in view (no other people, pets, curtains, fans, screens).
- Even, steady light. No strong sunlight or spotlights. Lights stay the same for the whole session.
- Mark the standing spot on the floor with tape (a cross for the centre, two marks for the feet).
- Put a **known-size reference** in view: a rigid box or bar with measured length (write the size in cm). Place
  it on the floor or a stand next to the standing spot, fully visible, not touching the person. Do not move it.

## 2. Set up the iPad

- Tripod or rigid mount, **portrait**, lens at about chest height, camera level (not tilted up or down).
- Distance: as close as possible while the whole body fits, head to feet, with a margin of about one hand
  above the head and below the feet, plus room for the arms. Usually 1.5-2.0 m.
- Write down the camera height and distance (cm).
- After this point, **do not touch or move the iPad** until both recordings are done. Start/stop from a
  distance if possible, or touch the screen very gently.

## 3. Recording 1: empty scene (5-10 s)

- Nobody in view, reference object in place.
- Start recording in Stray Scanner, wait 5-10 s, stop.

## 4. Recording 2: the person turning (30-45 s)

**Clothing**: close-fitting (sports leggings/shorts, fitted top), no loose shirts, skirts, jackets, scarves.
Hair tied up off the neck and shoulders. No shoes, or the same shoes every session. Remove watches, bags and
anything in pockets.

**Pose** (hold it the whole time):
- Stand on the floor marks, feet hip-width apart. **Thighs must not touch.**
- Arms straight, held **20-30 degrees away from the body** (a hand's width gap at the hips). Arms must not
  touch the torso and must not move during the turn.
- Head neutral, eyes forward at the horizon. Do not look at the iPad while turning.
- Breathe normally and gently. No talking.

**Turn**:
1. Start facing the iPad. Hold still for 2-3 s.
2. Turn **slowly and steadily on the spot** in one direction, in small steps of the feet, taking **30-45 s**
   for one full turn. Keep the body upright and the arms fixed; turn the whole body as one piece.
3. Finish facing the iPad again (a little past the start is fine). Hold still for 2-3 s.
4. Stop recording.

**How to turn (technique)**:
- Turn in **small shuffle steps**: lift one foot a few cm, move it a little, put it down, then the other foot.
  About 10-15 degrees per step, roughly **25-30 steps for one full turn** (about one step every 1.5 s).
- Keep the feet hip-width apart at every step; never bring them together or cross them.
- Turn **hips, shoulders and head together**, like a statue on a turntable. Do not twist the upper body first
  and let the legs follow.
- Stay on the centre mark: turn on the spot, do not walk in a circle or drift forward/back.
- Arms stay locked in place relative to the body (imagine holding a large ball between the hands and hips).
- Always turn the **same direction** every session (default: to the person's left, counter-clockwise seen from
  above).
- Practice: tape 4 small marks around the standing spot (front, left, back, right) at the edge of the feet.
  Aim to pass one mark every 8-10 s. A helper (not the person being scanned) may quietly count seconds aloud.
- Do one practice turn without recording first.

**Repeat if**: arms dropped or moved, the person stepped off the marks, lost balance, someone walked into
view, the iPad was bumped, or the turn took under 25 s or over 60 s. For repeatability studies, record three
good turns, stepping off and back onto the marks between them.

## 5. Export and upload

- In the Files app (On My iPad > Stray Scanner), find the two recordings, long-press each folder >
  **Compress** to make a `.zip`. Do not edit or re-save the recordings in any other app.
- Copy both zips to the computer (AirDrop, USB or cable), then upload in the web app: the person recording
  as the scan, the empty recording as the empty scene.
- Enter: pseudonymous subject ID (never the real name), clothing, reference object size, camera height and
  distance, and any deviations.

## Quick checklist

| Before recording | During the turn |
|---|---|
| Plain background, steady light | Arms 20-30 deg out, still |
| Floor marks, reference object visible | Feet hip-width, thighs apart |
| iPad portrait, level, whole body in view | Slow steady turn, 30-45 s |
| Empty scene recorded first, iPad untouched | Hold still 2-3 s at start and end |
| Close-fitting clothes, hair up | No talking, look forward |

## Fallback: ordinary Camera-app video (no LiDAR)

Same room, mount, pose and turn. Use the 1x lens, fixed resolution and frame rate, HDR video off, focus and
exposure locked (press and hold until "AE/AF LOCK"), location off. Transfer the original file without
re-encoding. Results from this path are lower quality (silhouette carving over-estimates hollow areas).

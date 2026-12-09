// Capture steps for a Stray Scanner body scan. Source: docs/capture_and_tape_protocol.md.
export default function CaptureGuide({ open = false }) {
  return (
    <details className="card guide" open={open}>
      <summary><span>Capture guide</span> <small>read before recording</small></summary>
      <div className="cols">
        <div>
          <h3>iPad (Stray Scanner)</h3>
          <ul>
            <li>iPad on a tripod, portrait, about 1.5 to 2 m away. Do not hold it.</li>
            <li>The whole body and some floor in view; plain backdrop, even light, nobody else in view.</li>
            <li>When done: Stray Scanner → share the recording as a .zip and upload it here.</li>
          </ul>
          <h3>Tanita BCM</h3>
          <ul>
            <li>Take the BCM reading in the same session and enter it under “Tanita BCM”.</li>
            <li>Body composition in the report comes only from this reading.</li>
          </ul>
        </div>
        <div>
          <h3>Person</h3>
          <ul>
            <li>Barefoot (or thin socks). Close-fitting clothes with some print; shorts or leggings, not jeans. Hair tied up.</li>
            <li><strong>A-pose, held for the whole turn</strong> (the scan checks it and marks numbers it affects as not reliable):
              <ul>
                <li>Both arms straight, 30 to 45° out from the body, the same on both sides, at the sides (not in front or behind).</li>
                <li>A clear gap between arms and body at waist and hip height: a fist-width or more; hands do not touch the thighs.</li>
                <li>Feet hip-width apart (about 20 to 30 cm between the ankles) on a floor mark; weight on both feet.</li>
                <li>Stand tall, look straight ahead, breathe normally; do not hold the breath or pull the belly in.</li>
              </ul>
            </li>
            <li>Turn slowly in place, one full turn in 40 to 60 s, and keep going about 30° past the start.</li>
          </ul>
          <h3>Accuracy</h3>
          <ul>
            <li>Published iPad LiDAR body scans agree with a tape to about ±3 cm. Until our own tape comparison is done,
              treat girths as indicative and compare visits of the same person.</li>
          </ul>
        </div>
      </div>
    </details>
  );
}

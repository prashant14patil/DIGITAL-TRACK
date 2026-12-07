# DIGITAL-TRACK Technical Plan

Dec 7, 2026 · @prashant patil

## Overview

DIGITAL-TRACK adds a LiDAR iPad 360-degree body scan next to the Tanita BCM, giving a Visbody-like report: 3D avatar, girths, posture and segment volumes, alongside Tanita's body composition. The BCM stays the core measurement; the scan assists it and does not replace it.

- **Client:** Tanita
- **Hardware we have:** Tanita BCM and a LiDAR-enabled iPad (no Mac)
- **Capture today:** Stray Scanner app on the iPad
- **Repo:** [github.com/prashant14patil/DIGITAL-TRACK](https://github.com/prashant14patil/DIGITAL-TRACK)

## How Visbody works

Visbody is a fixed machine: a turntable rotates the person once (about 32 seconds) while a fixed depth camera captures frames, and 8 hand-and-foot electrodes run BIA at the same time. Its software builds a 3D body, measures it, and merges the result with BIA composition into one report.

1. **Step on:** the person stands on the turntable and holds the handles, touching the 8 electrodes.
2. **Rotate and capture:** the turntable spins once; the depth camera (infrared + white light projection on the S30; the R-series uses Intel depth cameras) records depth frames.
3. **Known angle:** the motor speed is fixed, so each frame's angle is known in advance (inferred).
4. **Build the 3D body:** each depth frame becomes a partial point cloud, rotated by its angle and merged into one body. Visbody calls this "MUF" (multi-fusion dynamic reconstruction) and publishes no details.
5. **Skeleton and parts:** AI "3D bone point detection" finds joints and splits the body into parts.
6. **Measure:** circumference rings and lines are placed on the model at the keypoints: 9 or more girths, a 9-point posture check.
7. **BIA:** multi-frequency current through the electrodes; Visbody's "BIA and BDA fusion" gives 14 composition parameters.
8. **Report:** 3D avatar, girths, posture and composition, on paper, PDF or mobile.

Visbody publishes no model names, algorithms or peer-reviewed validation. Whether it uses SMPL is unknown.

## Our pipeline: from LiDAR video to report

The iPad only captures; every processing stage runs in Python on a laptop or server. Stages 5 and 6 are the hard engineering, because we have no turntable to give us each frame's angle.

1. **Video input:** RGB video, LiDAR depth maps (about 256 x 192 per frame) and camera data from Stray Scanner.
2. **Frame sampling:** keep about 36 sharp, high-confidence keyframes, one per roughly 10 degrees of rotation.
3. **Person segmentation:** mask out the floor, walls and background so only body pixels remain.
4. **Depth to 3D points:** convert each masked depth pixel to a 3D point with the camera intrinsics, giving one partial point cloud per frame.
5. **Align and fuse:** register the partial clouds into one 360-degree body with Open3D (ICP), then clean and downsample.
6. **Body model fit:** fit Anny to the fused cloud, shape shared across frames and a small pose change per frame, to absorb sway. Output: a clean watertight mesh, skeleton and body parts.
7. **Measure:** girths by slicing the fitted mesh at fixed landmarks, posture from joint positions, volumes per body part.
8. **Combine with Tanita BCM:** join scan results with BCM composition into one report.

In one line: video, keep the good frames, cut out the person, turn pixels into 3D points, stitch one body, fit a clean human model, measure it, add the BCM data.

## Visbody parts mapped to our setup

We already have the hardware for depth capture and body composition; the gaps are software for alignment, fitting and measurement, plus a way to get data out of the BCM.

| Visbody part | Status | Our alternative |
| --- | --- | --- |
| Depth camera (fixed) | Have it | iPad Pro rear LiDAR on a tripod at a set height and distance |
| Turntable | Decide | A: motorized turntable rated 150 kg or more. B: person turns slowly on a floor marker. C: person stands still, operator walks around |
| Known angle per frame | Build | Open3D ICP alignment; with a turntable, ArUco markers on its edge give the exact angle |
| Controlled booth | Set up | Plain backdrop, floor mark, person segmentation (Apple Vision or MediaPipe) |
| Capture software | Have it | Stray Scanner now; later a custom app (see Building without a Mac) |
| Merge frames into 3D body | Build | Open3D: point clouds, ICP, TSDF fusion or Poisson mesh |
| Skeleton and body parts | Build | Anny body model fitting; Apple Vision 3D body pose for starting keypoints |
| Measure girths and posture | Build | Own code: trimesh slicing at fixed landmarks, joint geometry for posture |
| 8 electrodes + impedance | Have it | Tanita BCM |
| Composition math | Have it | Tanita BCM's own validated equations |
| Weight input | Have it | Tanita BCM |
| Height input | Build | Measured from the scan, or a stadiometer |
| BCM-to-software link | Confirm | Tanita data export (USB, RS-232, Bluetooth or CSV, depending on model) |
| Processing computer | Set up | Python backend server, ideally with a GPU for fitting |
| Fusion + report | Build | Backend joins scan and BCM data into a web dashboard or PDF |

## Recommended stack and licences

Every stage can be built on commercially licensed or self-written components, with no royalties. The one rule: no SMPL-family model, OpenPose, SMPLify-X or BundleFusion without a paid licence, because they are free for research only.

| Stage | Recommended | Licence | Avoid |
| --- | --- | --- | --- |
| Capture | Stray Scanner now, own capture app later | Commercial OK (MIT) | Polycam, Scaniverse, Record3D as the production path (terms unverified) |
| Reconstruction | Open3D: background removal, ICP, optional TSDF | Commercial OK (MIT) | BundleFusion (research only) |
| Body model | [Anny](https://github.com/naver/anny) (NAVER LABS Europe), default "anny" topology | Commercial OK (Apache 2.0, assets CC0) | Anny "smplx" topology; SMPL, SMPL-X, STAR, SUPR, SKEL (paid licence) |
| Model fitting | Own PyTorch optimizer: point-to-surface loss, shape prior, pose regulariser | Commercial OK (own code) | SMPLify-X, VIBE, PARE, IP-Net (research only or need SMPL) |
| Keypoints / posture | Apple Vision 3D body pose + fitted Anny joints | Commercial OK (Apple API) | OpenPose (non-commercial) |
| Measurement | Own module: vertex landmarks, trimesh plane slicing, per-part volumes | Commercial OK (own code; trimesh MIT, unverified) | SMPL-Anthropometry (needs SMPL files) |
| Composition + report | Tanita BCM data + own backend | Commercial OK (own code) | Tanita data interface: confirm with client |

If the client insists on SMPL, Meshcapade lists a commercial SMPL licence at EUR 1,500 per year for micro-companies and EUR 25,000 for SMEs ([Meshcapade](https://meshcapade.com/assets/body-models)); prices may change, and SMPL-X and SKEL are by negotiation.

## Building without a Mac

No Mac is needed to prototype: Stray Scanner captures on the iPad and all processing runs in Python on a Windows or Linux laptop. A Mac, or a substitute for one, is needed only when we build our own capture app.

| Option | How | Cost | Notes |
| --- | --- | --- | --- |
| Stray Scanner (now) | Export via Files app to Drive or OneDrive, or USB | Free | Enough to build and demo the whole pipeline |
| Swift Playgrounds on iPad | Write and run SwiftUI apps on the iPad; can submit to the App Store | Free (USD 99/year to publish) | First choice for our own app; test a small LiDAR depth demo first |
| Cloud Mac | Remote Mac with Xcode (MacinCloud, GitHub Actions macOS runners) | About USD 20 to 30/month | Full Xcode; install via TestFlight |
| Expo / React Native, EAS cloud build | Build iOS apps from Windows | Free tier | LiDAR depth needs a custom native Swift module |

Safari web apps cannot read LiDAR depth. Forking Stray Scanner needs Xcode, so without a Mac we either keep using it as-is or write a new capture app in Swift Playgrounds.

## Buy vs build

Build the Anny-based pipeline as the product, because it is the only route where we own every part and pay no royalties. Keep Prism Labs as the fallback if the client wants speed over control. No SDK accepts BIA data, so BCM fusion is custom work on every path.

| Option | What it gives | Pricing | Fit for DIGITAL-TRACK |
| --- | --- | --- | --- |
| [Prism Labs](https://prismlabs.tech/developers) | iOS, Android SDKs; avatar, measurements, body-fat estimates from a guided video scan | Per active user per month; 90-day free sandbox | Closest match; DXA-validated (RMSE 4.5% body fat, [Tinsley et al. 2024](https://frontiersin.org/journals/medicine/articles/10.3389/fmed.2024.1485450/full)); powers Fit3D's tablet scanner. iPad, LiDAR and data-ownership terms unknown |
| [3DLOOK FitXpress](https://3dlook.ai/pricing/) | 80+ measurements and body-fat estimates from two photos | From USD 1,000/month for 500 requests | Ignores LiDAR, weakening the 360-degree LiDAR story |
| Meshcapade Me API | SMPL-X avatar mesh from images | Not public | Avatar engine, not a measurement product |
| Build our own | Full pipeline on Anny + Open3D | Our time only | Recommended |

## Risks and open questions

Accuracy is the biggest risk: published iPad LiDAR results on living people show limits of agreement of about plus or minus 3 cm ([PMC11054930](https://pmc.ncbi.nlm.nih.gov/articles/PMC11054930/)), so we promise centimetre-level girths until our own validation says otherwise.

- **Accuracy:** low depth resolution (256 x 192) and body sway on free rotation. Mitigate with an A-pose, a floor marker, optionally a turntable, and model fitting.
- **Licence contamination:** one non-commercial dependency (an SMPL file, OpenPose, Anny's "smplx" topology) taints the product. Keep a dependency licence register.
- **Health claims:** composition stays anchored to the Tanita BCM; posture is labelled wellness screening, never diagnosis.
- **Tanita data access:** no public third-party interface found for the BCM; needed for the combined report.
- **Licence notices:** MIT and Apache 2.0 still require shipping notices; Apache 2.0 requires marking changed files.

Open questions:

- [ ] Which Tanita BCM model does the client use, and how does it export data?
- [ ] Does Prism support iPad and LiDAR, and who owns scan data?
- [ ] Confirm licences marked unverified: MediaPipe, MMPose, trimesh weights and code.
- [ ] Does Anny's code provide per-part segmentation labels?
- [ ] What accuracy tolerance does ISO 20685-1 set (paywalled)?

## Next steps

Start with a working prototype on the hardware we have, then validate it against a tape measure before promising accuracy to Tanita.

- [ ] Ask Tanita how the BCM exports data, and for the model number
- [ ] Capture 5 to 10 test scans with Stray Scanner in an A-pose against a plain backdrop
- [ ] Build stages 2 to 5 in Python: frame sampling, segmentation, point clouds, Open3D fusion
- [ ] Fit Anny to the fused cloud and compute waist, hip and chest girths
- [ ] Compare scan girths with tape measurements on the same people
- [ ] Decide turntable vs free rotation based on the first results
- [ ] Try a small LiDAR capture app in Swift Playgrounds on the iPad
- [ ] Email Prism Labs about iPad support and data ownership, as the fallback option

Sources: [Visbody](https://visbody.com/?p=1993), [Anny](https://github.com/naver/anny), [Meshcapade body models](https://meshcapade.com/assets/body-models), [SMPL-X licence](https://smpl-x.is.tue.mpg.de/modellicense.html), [Stray Scanner](https://github.com/strayrobots/scanner), [ARKitScenes](https://arxiv.org/pdf/2111.08897v2).

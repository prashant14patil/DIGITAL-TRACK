> **LEGACY (2026-12-07).** Kept for reference only; the project now follows [docs/plan/technical_plan.md](plan/technical_plan.md) and [docs/plan/stack_research.md](plan/stack_research.md). See [CLAUDE.md](../CLAUDE.md).

# POC plan: digital human, shape/posture findings, and body-composition integration

Status: **PROPOSED, 2026-12-01**. Needs approval before the schema, module and doc changes in section 9.
Scope rules: [CLAUDE.md](../CLAUDE.md). Current implementation: [architecture.md](architecture.md).

## 1. Goal

From one Stray Scanner `.zip` (RGB + LiDAR, person turning 360 degrees in front of a fixed iPad) the web app produces:

1. A **measuring mesh**: metric, unmodified geometry. Every number comes from this mesh.
2. A **digital human**: a clean, complete body fitted to that mesh, close to the real person, used for viewing,
   landmarks and left/right labelling. It never supplies a number.
3. **Shape, posture and symmetry features**, each with a status (`measured` / `estimated` / `unreliable` /
   `unavailable`).
4. **Findings**: features compared with published screening thresholds (single scan) and with the person's own
   earlier scans (trend). Each finding carries its evidence and a **non-diagnostic suggestion** (for example
   "consider discussing with a clinician"). No diagnosis, no disease names as conclusions.
5. **Later**: body-composition readings (BMI, Tanita/BCM) shown next to the geometry, kept as a separate source.

What the POC must prove: on our iPad, rig and protocol, (a) measurements agree with tape within a stated error,
(b) repeat scans agree well enough that a reported change is real, and (c) each finding fires only when (a) and
(b) allow it.

## 2. Where we are (audited 2026-12-01)

| Piece | State |
|---|---|
| Stray zip upload, immutable raw, SHA-256, unpack | works (web) |
| RGB-D tracked reconstruction (`rgbd/tracked.py`): SIFT+depth poses, pose graph, two-pass TSDF, RGB-sharpened masks, mesh QC, gated refined mesh | works on 1 real recording; **not validated** |
| Body measurements (`measurement/body.py`, `body-provisional-2`): height, chest/waist/hip, upper arm, thigh | provisional; all `unreliable` (no tape reference yet) |
| Digital human (`experimental/template_fit.py`): CC0 MakeHuman base fitted to the scan (height map, arm angle, one chest girth factor) | works; display only |
| Readings store (`api/readings.py`): manual Tanita-style entries (weight, fat %, muscle, segments) | works; not linked to scans |
| Posture features, findings engine, trend comparison, subject history | **not built** |
| Validation on this rig (known object, tape, repeat scans) | **not done**: the main blocker for any finding |

Known problems with the first real recording: arms moved and touched the torso, thighs together, 112 s turn,
2.2 m distance (10 mm per depth pixel), loose shirt, no known-size reference, RGB decode one frame off in
`rgbd.stray.iter_rgb_frames`.

New upload `up_20261201T063750Z_4586bd` ("rudra", 152 MB Stray zip) is not yet processed. It is the first
candidate for the protocol check in Milestone M0.

## 3. Architecture of the POC

```text
Stray .zip ─► ingest (immutable) ─► recording check ─► RGB-D tracked reconstruction
                                                          │
                                   measuring mesh (metric, unmodified) ──────────────┐
                                          │                                          │
                              digital human fit (template)                features (numbers)
                              landmarks, L/R, regions,                    shape / posture / symmetry
                              pose normalisation (display, aid)           with status + uncertainty
                                          │                                          │
                                          └────────────► findings engine ◄───────────┘
                                                         ├─ single-scan rules (published thresholds)
                                                         ├─ trend rules (change > our measured SDC)
                                                         └─ readings (BMI / BCM, separate source)
                                                                     │
                                                         web: avatar + overlays + findings + history
```

Two-layer rule: **measuring mesh = numbers; digital human = look and landmark help.** A landmark found on the
template is mapped back to the measuring mesh and the value is measured there. If the mapping is uncertain,
the value is `estimated`.

## 4. Digital human ("close to the real person")

The LiDAR depth is 256x192, so fine detail (face, fingers) cannot come from the scan. That is why we use a
template. The template provides the look, and the scan sets the shape.

| Step | What | Why |
|---|---|---|
| D1 | Keep the current MakeHuman CC0 fit as the baseline | it works now; user-approved look |
| D2 | Evaluate **Anny** (NAVER LABS, Apache-2.0 code, MakeHuman CC0-derived assets, WHO-calibrated shape space across ages, PyTorch, differentiable) as the fitting model | fit shape parameters and pose by optimisation instead of hand rules; better match at waist/hip/limbs. **Check:** the package can download non-commercial assets on demand. Use only CC0/Apache assets |
| D3 | Fit = optimise shape + pose so the template surface matches the measuring mesh (point-to-surface, robust loss, only on `measured` regions; clothing-loose regions get low weight) | "close to the real person" becomes a number: deviation RMS / P95 per region, shown in the UI |
| D4 | Pose normalisation: repose the fitted body to a standard A-pose for side-by-side and over-time comparison | posture/shape comparisons across visits need the same pose. Published 3D-optical work found reposing improves consistency (Shape Up! Adults) |
| D5 | Landmarks from the template (acromions, C7, iliac crest level, knee, ankle) transferred to the measuring mesh | needed for posture features and limb slices |
| D6 (research, later) | Photoreal texture or Gaussian-splat avatar from the RGB frames | looks only; never in the measurement path |

Acceptance for the digital human: torso deviation from the measuring mesh is reported per region; it is
refused above the existing gross limits; head, hands and feet are shown pale ("not measured").

SMPL/SMPL-X are not used because of their licence (non-commercial, registration required), as already decided.

## 5. Features (all computed on the measuring mesh)

### 5.1 Shape
| Feature | Definition | Notes |
|---|---|---|
| Height | floor plane to head top | already built; hair included, flagged |
| Waist, hip, chest circumference | closed torso contour at defined levels, arms excluded | needs arms away from the torso; with a loose shirt, status ≤ `estimated` |
| Circumference profile | girth vs height every 1 cm | stored for trend comparison |
| Waist-to-height ratio (WHtR) | waist / height | needs no weight |
| Waist-to-hip ratio (WHR) | waist / hip | |
| Body Roundness Index (BRI) | 364.2 − 365.5·√(1 − (WC/2π)² / (0.5·H)²) (Thomas 2013) | needs no weight |
| ABSI | WC / (BMI^(2/3) · H^(1/2)) | **needs weight** → enabled once BMI/BCM data arrives |
| Volume, regional volumes | closed mesh only | `unavailable` unless closure is documented |

### 5.2 Posture (standing, standard pose)
| Feature | Definition (proposed) |
|---|---|
| Shoulder height difference | L vs R acromion-region height, mm |
| Trunk lateral shift / lean | C7 projection vs the mid-point between the heels; torso axis tilt in the frontal plane |
| Pelvic level proxy | L vs R height of the hip contour maximum (iliac crest is not visible through clothing: `estimated`) |
| Back surface asymmetry | L/R depth difference of the back surface at thoracic and lumbar levels (surface-topography style) |
| Sagittal profile | kyphosis/lordosis indices from the back midline contour; head-forward offset (ear/head centroid vs C7 vertical) |
| Overall sway risk | 0°/360° consistency (already a QC item): a posture value is invalid if the person moved |

### 5.3 Symmetry
| Feature | Definition |
|---|---|
| Upper-arm, forearm, thigh, calf circumference L vs R | perpendicular to the limb axis at template landmarks |
| Limb volume L vs R (%) | segment volumes between landmarks; closure required |

## 6. Findings engine

A **finding** = feature value + rule + evidence + suggestion + the gates it passed. Stored in
`processing/<run_id>/findings.json` (new schema, needs approval). Proposed module:
`digitaltrack/findings/` (rules as versioned data, `rules-0.1.yaml`, not code).

### 6.1 Gates (a finding is shown only if all pass)
1. Every input feature is `measured` (or `estimated` where the rule allows it, shown as such).
2. Scan QC passed (coverage, sway, mesh, scale reference present).
3. The feature's measured error on our rig (validation, section 8) is small compared with the rule's threshold
   margin. Before validation **no finding is shown to an end user**, only in a developer/diagnostic view.
4. For trends: change > the **smallest detectable change (SDC/MDC)** that we measure in our own repeat study.
   For orientation only: published commercial 3D scanners report circumference MDC90 around 1–2 cm between
   days (Styku S100). That is their device; we must measure ours.

### 6.2 Single-scan screening rules (initial set; thresholds from published guidance)
| Rule | Threshold | Evidence | Suggestion wording (draft) |
|---|---|---|---|
| WHtR | ≥ 0.5 increased, ≥ 0.6 high | NICE (UK) 2022 obesity guidance: keep waist < half height | "Your waist is more than half your height. This pattern is linked to higher cardiometabolic risk in population studies. Consider discussing it with a healthcare professional." |
| Waist circumference | ethnicity- and sex-specific: Europid men ≥ 94 / ≥ 102 cm, women ≥ 80 / ≥ 88 cm; South Asian men ≥ 90 cm, women ≥ 80 cm (IDF/WHO) | IDF consensus, WHO 2008 | as above; requires recorded ethnicity group (optional field) or show the generic rule only |
| WHR | men ≥ 0.90, women ≥ 0.85 | WHO 2008 expert consultation | as above |
| BRI / ABSI | shown as values with a population percentile, **no cut-off flag** (associations with mortality are U/J-shaped, cohort-specific) | Thomas 2013; Krakauer 2012; Japanese cohort 2026 | informational only |
| Limb volume asymmetry | ≥ 10 % (classic), 5–10 % "early" band; one 2025 study proposes 7.5 % | lymphedema literature (UCSF 3D-scanner vs tape study; Annals of Surgery 2025) | "Your left and right arms differ in volume by X %. If you have had surgery or treatment affecting lymph nodes, or notice swelling, consider asking your clinician." |
| Thigh circumference asymmetry | > 1 cm side-to-side (rehab rule of thumb 0.5–1 cm); normal volume asymmetry ~3–5 % | ACL rehab literature; 3D-scan study (MOVE4D) | "Thigh difference of X cm. During rehabilitation this is often tracked; share with your physiotherapist." |
| Shoulder / pelvic / trunk asymmetry | observation band only until validated (evidence on surface measures vs X-ray is moderate: r ≈ 0.4–0.7) | surface topography reviews (COSMIN meta-analysis), mobile 3D scanning vs scoliometer | "A visible left/right difference in trunk shape was observed. Surface shape cannot measure the spine. If this is new or growing, consider a clinical posture assessment." |
| Sagittal posture | observation only; thoracic surface vs X-ray moderate (r ≈ 0.7), lumbar weak | surface topography validity studies | informational |

### 6.3 Trend rules (longitudinal)
* Compare only scans of the same pseudonymous subject with compatible versions (definition, algorithm,
  protocol, clothing class).
* Flag "changed" only when |Δ| > SDC (ours) and the direction is consistent over ≥ 2 later scans (avoid
  one-scan noise). Show the trend line with its uncertainty band.
* Examples: waist increasing > SDC across 3 scans; widening limb asymmetry; increasing shoulder height difference.

### 6.4 Wording and regulatory guard rails
* Wellness framing: describe shape, compare with published population thresholds, suggest seeing a professional.
  Never name a disease as the user's condition, never estimate a clinical value (Cobb angle, fat mass, visceral
  fat) from geometry.
* FDA (January 2026 general-wellness and CDS updates) allows non-invasive wellness products to suggest
  medical evaluation when a reading is outside a normal range, as long as they don't diagnose. Patient-facing
  recommendations are not covered by the CDS exclusion. In the EU, software that gives information for
  diagnostic or therapeutic decisions falls under MDR Rule 11 (class IIa or higher). **If the product will be
  used by clinicians or in patient care, get regulatory advice before any finding reaches a patient.** For the POC,
  findings are internal/research output.

## 7. BMI / body-composition integration (next phase)

Already exists: `api/readings.py` stores manual readings (weight, fat %, muscle, segments).

| Step | What |
|---|---|
| B1 | Link readings to scans: `subject_id` + date; readings stay a separate source ("bia_device" / "manual"), never mixed into geometry |
| B2 | BMI = weight / height². Height from a stadiometer if given, else from the scan (shown with its uncertainty and source) |
| B3 | Enable weight-dependent shape indices (ABSI) |
| B4 | Side-by-side view: geometry (waist trend, regional girths) next to composition (fat %, segmental values). Correlation shown as observation, not as a derived measurement |
| B5 (research) | With enough paired data, study whether shape adds information beyond BMI/BIA (published 3D-optical work vs DXA shows strong shape–fat-mass association). **Any composition estimate from shape is out of scope for the product** (CLAUDE.md); research only, with its own approval |
| B6 | Importers: Tanita CSV/GMON export (format to be checked on a real file) |

Open question for the team: is the incoming data **BMI only** (height + weight) or a **body-composition monitor**
(Tanita BIA: fat %, muscle, segmental)? The plan supports both; B6 depends on the file format.

## 8. Validation (gate for every finding)

| Stage | Protocol | Output that unlocks |
|---|---|---|
| V1 Scale | known-size object in every capture (e.g. 1.000 m rigid bar or a box); also a cylinder of known circumference | scale residual per scan; circumference error on objects |
| V2 Mannequin or rigid object, 5 repeats | full capture → upload → result | repeatability without breathing/sway |
| V3 Human pilot | 5–10 people × 3 scans with repositioning, same day + another day; tape by a trained measurer (ISAK-style, 2 repeats); tight clothing | MAE, bias, Bland–Altman, ICC, **SDC per measurement** |
| V4 Posture | same pilot: visual markers on acromions/C7/PSIS on some scans, plus a plumb-line/photo reference; scoliometer if available | agreement of posture features; which posture rules may leave "observation only" |

Rule enable criteria (proposal): a single-scan rule is enabled when the feature's 95 % limits of agreement
are narrower than the distance between the rule's bands (for example waist error < ±2 cm). A trend rule uses our SDC.
Published results set expectations only: iPhone/iPad LiDAR reports ~2 cm RMSE on validation shapes, and app-based
waist estimates reach MAE about 3 cm. Our own numbers decide.

## 9. Milestones (small, testable)

| # | Deliverable | Exit criterion |
|---|---|---|
| M0 | Process "rudra" upload; fix the one-frame RGB offset in `rgbd.stray`; update capture protocol (arms 20–30° away, feet hip-width, tight clothing, 30–45 s steady turn, closest distance where the full body fits, reference bar visible, 3 repeat turns) | recording check passes on a new capture |
| M1 | Scale from the reference object (detect bar/box, scale residual in QC) | scale residual reported per scan |
| M2 | V1 + V2 validation | object circumference error and repeatability reported |
| M3 | Digital human v2: Anny evaluation vs MakeHuman fit (per-region deviation), pose normalisation, landmark transfer | deviation table; decision memo |
| M4 | Features: shape indices + posture + symmetry, versioned definitions (`body-provisional-3`) with tests on synthetic bodies of known asymmetry/tilt | unit tests reproduce injected asymmetry/tilt within tolerance |
| M5 | Findings engine + `findings.json` schema + rules file; developer view in the web app (all findings marked "not validated") | rules fire correctly on synthetic cases; gates block unvalidated features |
| M6 | Subject history: scans per pseudonymous ID, trend charts with SDC band | two scans of the same person compared in the UI |
| M7 | V3/V4 human pilot → SDC per feature → enable rules that pass | validation report (`validation-report` skill) |
| M8 | BMI/BCM integration B1–B4 (+ B6 when a real file arrives) | readings linked to scans, BMI and ABSI shown with sources |

## 10. Decisions needed (approval)

1. Update CLAUDE.md to the RGB-D (Stray) primary direction and add this findings scope. It still describes the
   RGB-video/turntable plan.
2. New `findings/` package + `findings.json` schema + `rules-*.yaml` format.
3. Evaluate Anny as the fitting model (licence check of every asset pulled).
4. Optional ethnicity-group field in session metadata (needed for correct waist thresholds; sensitive data).
5. Regulatory stance for findings beyond the internal POC.

## 11. Sources (research, 2026-12-01)

LiDAR / scanning accuracy
- iPhone 12 Pro LiDAR human body measurement: https://www.researchgate.net/publication/358080588
- Handheld LiDAR (iPad Pro) body measurement validation: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10820714/
- iPhone LiDAR accuracy across models: https://www.tandfonline.com/doi/full/10.1080/2150704X.2026.2720055
- Smartphone 3D app waist MAE vs tape: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11606355/
- Smartphone ML anthropometrics vs tape: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10442791/
- Styku S100 reliability / MDC: https://informahealthcare.com/doi/full/10.1080/1091367X.2020.1751634
- NX-16 test-retest: https://link.springer.com/article/10.1007/s11332-019-00611-8
- Scanner vs tape not interchangeable: https://pmc.ncbi.nlm.nih.gov/articles/PMC5345820

Shape indices and risk
- BRI and ABSI vs BMI, national cohort 2026: https://pmc.ncbi.nlm.nih.gov/articles/PMC12860135/
- BRI and cardiometabolic risk (17,000 adults): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7885560/
- ABSI and mortality in elderly: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11508734/
- 3D optical shape vs DXA (Shape Up!): https://pmc.ncbi.nlm.nih.gov/articles/PMC6885475 ; reposing: https://pmc.ncbi.nlm.nih.gov/articles/PMC8570991

Posture
- 3D scanner torso shape in scoliosis: https://journals.lww.com/spinejournal/abstract/2012/05150/accuracy,_reliability,_and_validity_of_a.9.aspx
- Surface topography reliability meta-analysis (COSMIN): https://pmc.ncbi.nlm.nih.gov/articles/PMC13528149/
- Markerless surface topography + CNN screening: https://www.nature.com/articles/s41598-025-92551-2
- Mobile 3D scanning vs scoliometer: https://d-nb.info/1366789512/34
- Arm position changes ST lordosis: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3848382/
- Kinect spinal curvature: https://radar.brookes.ac.uk/radar/file/892ccaec-6072-41aa-ae18-0d1f88aa7346/1/

Limb asymmetry
- 3D scanner vs tape for lymphedema (UCSF): https://escholarship.org/uc/item/7jd146m8
- 7.5 % threshold proposal: https://pubmed.ncbi.nlm.nih.gov/41220050/
- Thigh asymmetry after ACL (3D scan): https://www.ibv.org/?p=56569 ; circumference vs strength: https://ijspt.scholasticahq.com/article/138312.pdf

Digital human
- Anny body model (Apache-2.0): https://arxiv.org/abs/2511.03589 ; https://pypi.org/project/anny/
- Gaussian avatars from monocular video: https://arxiv.org/html/2501.07104v1 , https://www.arxiv.org/pdf/2502.19441

Regulatory
- FDA 2026 wellness/CDS updates: https://www.ropesgray.com/en/insights/alerts/2026/01/fda-adapts-with-the-times-on-digital-health-updated-guidances-on-general-wellness-products ; https://innolitics.com/articles/clinical-decision-support-and-general-wellness-guidance-updates/
- EU MDR Rule 11: https://blog.johner-institute.com/regulatory-affairs/mdr-rule-11/

Thresholds quoted from guidance known before this search (verify exact text before use in the product):
NICE 2022 WHtR advice; IDF/WHO 2008 waist and WHR cut-offs; Thomas et al. 2013 (BRI); Krakauer & Krakauer 2012 (ABSI).

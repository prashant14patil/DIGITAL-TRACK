# Visbody internals: what is public (research 2026-12-08)

Purpose: find out how Visbody's scanners work inside, to decide what DIGITAL-TRACK should copy.
Every point below is tagged **[stated]** when a source says it, or **[inferred]** when it is our engineering
reading. Visbody publishes no technical paper, teardown, GPU spec or algorithm description.

## Company

- Visbody Intelligent Technology Co., Ltd (西安维塑智能科技), Xi'an. Formerly 西安蒜泥电子科技 (renamed 2021).
  Founder Yang Shaoyi (杨少毅), CTO Zhiwei Chu (褚智威). First prototype 2015, first 3D body measuring device 2017. [stated]
- Says it holds 139 to 180+ patents (the figures differ between sources). We found none that describes the scanning
  pipeline. The one patent we read, CN106235486A (2015, Yang and Chu), covers a dome of cameras plus a speckle
  projector for clothing sizes. It has no turntable and no reconstruction detail. [stated]

## Hardware per product

| Model | Sensing | Motion | Scan time | Body composition |
|---|---|---|---|---|
| Early (2017) | Intel RealSense depth | turntable | ~32 s | BIA |
| S30 / M30 | "3D depth vision sensor" / "depth-sensing cameras" (count and brand not stated) | motorised turntable, 450–600 mm, max 180 kg | ~32 s (30–40 s) | BIA (4 core values on M30) |
| R-series (older brochure) | 3 built-in Intel depth cameras + 1 RGB | stated in search snippet only | – | 8-electrode BIA, 5/50/250 kHz |
| R60 (posture/spine) | "structured light + moiré topography", 3D depth sensor | no turntable mentioned | 30–35 s | scale ±0.1 kg |

All rows are [stated] by vendor pages. The R-series line comes from a brochure that returned 403, so we only have
the search engine's summary of it.

## Processing

- Vendor names: "MUF – multi-fusion dynamic reconstruction" (turntable + depth camera), "3D bone (skeleton) point
  detection" for posture, a "real 3D body model recognition and understanding algorithm" for segmentation and girth
  marking, "BIA and BDA fusion" for 14 composition values. [stated, marketing names only]
- Where it runs: the R60 says data is stored locally, works offline and is backed up to the cloud. Reports go to A4
  print, a mobile H5 page and a web back end. [stated]
- GPU: **not stated anywhere.** [inferred] The unit is mains powered (M30 120 W, R60 300 W) and works offline, so
  reconstruction most likely runs on an embedded PC in the column. That is plausibly an x86 or ARM board with an
  integrated GPU, not a data-centre GPU. With RealSense-class sensors and a known turntable angle, a
  KinectFusion-style TSDF fusion with template fitting runs in seconds without a large GPU.
- [inferred] "Dynamic" reconstruction means they correct for sway during the rotation. The usual way is to fit a
  body template or parametric model to the fused or per-frame data. That is the same role our Anny fit (stage 6)
  plays.
- Accuracy: only "millimetre-level" marketing claims. We found no peer-reviewed validation of Visbody.

## What this means for DIGITAL-TRACK

1. **The turntable is the core of their design.** Every girth product rotates the person at a known speed in front
   of a fixed depth sensor. That removes the hardest problem we have (stages 5 and 6 without a known angle). This is
   strong evidence for open decision A (motorised turntable, ArUco angle).
2. **Body composition comes from BIA, not geometry.** That matches our rule: composition only from the Tanita BCM.
3. **Posture comes from 3D skeleton points on the model**, as in our stage 7.
4. **Sensor:** a fixed RealSense-class sensor plays the part of our iPad LiDAR. A fixed iPad on a stand with the
   person on a turntable is the closest copy of their setup.
5. **Compute:** nothing points to heavy GPU needs. A laptop CPU or a modest GPU for the PyTorch Anny fit is enough.
6. **Accuracy claims:** keep our ±3 cm wording. "Millimetre-level" is unvalidated marketing, not a benchmark.

## Open, needs direct contact

Exact sensor model and count per current model, the embedded computer, the fusion algorithm and any validation
data. Ask hello@visbody.com or a distributor demo. A sales demo could also show us whether the column holds a PC.

## Sources

- https://visbody.com/visbody-m30/ , https://visbody.com/blog/staticblocks/s30-parameter/ , https://visbody.com/?p=1993
- https://visbody.com/visbody-r60/ , https://visbody.com/visbody-tech/
- https://visbody.com/blog/visbody-3dbody-tech-2026-switzerland-keynote/
- https://visbody.com/blog/the-future-of-body-posture-assessment-with-visbody-m30/ (RealSense mention)
- https://tech.chinadaily.com.cn/a/201909/05/WS5d70a555a31099ab995de289.html
- https://patents.google.com/patent/CN106235486A/en
- Search snippet of https://image.archify.com/catalog/supplier_brochures/7313-639fa-1659601112visbodybrochure.pdf (403 on fetch)

# CAD-Guided Assembly Inspection — Problem Statement 1

![Python](https://img.shields.io/badge/Python-3.11-blue) ![OpenCV](https://img.shields.io/badge/OpenCV-computer%20vision-green) ![Status](https://img.shields.io/badge/status-experimental-orange)

## Overview
Identify expected assembly components using a CAD rendering, stencil mask, part mapping JSON and real photograph. Generate annotated CAD and real images and a report for every JSON entry. No web app or notebook required.

## Method
1. Parse Name and StencilValue from JSON; decode BMP stencil IDs (red channel on supplied data).
2. Extract connected visible regions; reject fragmented or insufficient mask regions.
3. Attempt SIFT/ORB registration with RANSAC and geometric checks. For these samples use manually estimated coplanar landmarks in `points/` because automatic registration failed.
4. Project masks with nearest-neighbor homography. Reject centers outside the calibrated plane; this is not a full 3D registration.
5. Compute local edge/texture and boundary evidence. For case1 use the original real photograph as an assumed known-good reference with identical geometry; compare local pixel MAE and texture ratio. Case2 uses provisional face-on bolt texture thresholds. DINOv2 is an optional experimental agreement gate, not the basis of the saved results.
6. Classify and save outputs. Green = present; red = absent; amber = uncertain; grey = insufficient registration/visibility. Scores are heuristic, not probabilities.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run_all.py
```
Optional experimental AI inference: `python run_all.py --dino` (downloads pretrained weights; not tested here). This overwrites the calibrated outputs, so back them up first.

Single image:
```powershell
python main.py --case data/case1 --real data/case1/BG_00_TestImage.png --reference data/case1/BG_00.png --points points/case1.json --out outputs/test1
```
For another viewpoint use `python pick_points.py --case data/case1 --real PATH --out points/new.json`, select four corresponding coplanar landmarks clockwise, then pass that JSON to main.py. Do not reuse landmarks or reference photo for a different camera pose without registration.

## Dataset
[Original supplied dataset](https://drive.google.com/drive/folders/1Jp_nGoG2EEFBWZ1fMJTdEDb9Kz5BJzCa). Case1 contains the base and three test photographs; case2 contains one photo. Both JSONs list 32 parts. `data/` is included in the local package; verify permission before redistributing employer-provided data publicly. If excluded, download from the original link and restore the directory structure.

## Actual generated results (classical baseline)
| Image | Present | Absent | Uncertain | Insufficient CAD visibility |
|---|---:|---:|---:|---:|
| BG_00 | 11 | 0 | 4 | 17 |
| BG_00_TestImage | 9 | 2 | 4 | 17 |
| BG_00_TestImage2 | 9 | 0 | 6 | 17 |
| BG_00_TestImage3 | 9 | 0 | 6 | 17 |
| case2 | 4 | 2 | 3 | 23 |

### BG_00
![Generated CAD and real overlays](outputs/calibrated/BG_00/preview.jpg)

[CSV report](outputs/calibrated/BG_00/inspection.csv) · [JSON diagnostics](outputs/calibrated/BG_00/inspection.json)

### BG_00_TestImage
![Generated CAD and real overlays](outputs/calibrated/BG_00_TestImage/preview.jpg)

[CSV report](outputs/calibrated/BG_00_TestImage/inspection.csv) · [JSON diagnostics](outputs/calibrated/BG_00_TestImage/inspection.json)

### BG_00_TestImage2
![Generated CAD and real overlays](outputs/calibrated/BG_00_TestImage2/preview.jpg)

[CSV report](outputs/calibrated/BG_00_TestImage2/inspection.csv) · [JSON diagnostics](outputs/calibrated/BG_00_TestImage2/inspection.json)

### BG_00_TestImage3
![Generated CAD and real overlays](outputs/calibrated/BG_00_TestImage3/preview.jpg)

[CSV report](outputs/calibrated/BG_00_TestImage3/inspection.csv) · [JSON diagnostics](outputs/calibrated/BG_00_TestImage3/inspection.json)

### case2
![Generated CAD and real overlays](outputs/calibrated/case2/preview.jpg)

[CSV report](outputs/calibrated/case2/inspection.csv) · [JSON diagnostics](outputs/calibrated/case2/inspection.json)

## Validation and limitations
- All five supplied images executed with the manual plane landmarks; two synthetic unit tests check mask decoding, output creation and safe failure without alignment.
- Automatic registration failed on all five supplied photographs. Manual points were estimated from the images, not calibrated measurements.
- The original case1 photo is assumed complete for reference comparison. Its self-comparison is not an independent test. The thresholds were developed on these samples, not held-out data.
- The system cannot determine hidden components from a single view. Some thin or fragmented masks are rejected. Nonplanar surfaces may be misregistered even when their centers fall within the selected plane.
- Changed appearance does not necessarily mean absence; uncertain states are retained. The supplied test2 and test3 changes are not conclusively classified.
- DINOv2 inference has not been verified in this environment. No ground-truth labels or independently measured accuracy are available. This is an experimental solution, not a production-ready or fully validated detector.

## Repository layout
`inspection.py`: loader, masks, evidence, reports; `registration.py`: SIFT/ORB; `deep_features.py`: optional pretrained model; `main.py`: CLI; `run_all.py`: reproducible batch; `pick_points.py`: manual landmarks; `points/`: sample landmarks; `tests/`: unit tests; `outputs/calibrated/`: actual generated artifacts.

# sensync + MMAUD image/radar drone detection and tracking

This repository contains:

1. **sensync**, a sensor-agnostic Python package for multi-sensor time alignment, spatial (rotation) alignment,
   multi-target tracking and label generation;
2. experiment code applying it to the **MMAUD** anti-UAV dataset (fisheye image + radar + Leica ground truth) and to
   **Anti-UAV RGB-T** (visible + thermal cameras) for drone detection, sensor fusion and tracking;
3. a small trained **drone detector CNN** (65,554 parameters) with a run script.

Only code and small result files are included. **The MMAUD dataset is NOT included**; it is licensed for academic research
use only and must be obtained from its authors. All numbers below are copied from `sensync/FINDINGS.md`, `model/README.md`
and the result files in `experiments/`.

## Contents

| Folder | What is in it |
|---|---|
| `sensync/` | Sensor-agnostic multi-sensor recording alignment package: time alignment (cross-correlation, multi-channel `linear_map`, clock drift, loop closure), spatial alignment (Kabsch), multi-target tracking (`associate_tracks`, camera-motion `stabilize`), label generation/filling, canonical export. Tests are in `sensync/tests/`, benchmark scripts in `sensync/bench/`, detailed measurements in `sensync/FINDINGS.md`. |
| `experiments/mmaud_v1/` | MMAUD V1 (5 sequences: Avata, M300, Mavic2, Mavic3, Pham4): radar time/space alignment, image label generation from ground truth (GT) with sensync, candidate generation + CNN detection, radar fusion, tracking and 1 s ahead forecasting. Result JSONs and track outputs (`track_*.csv`). |
| `experiments/mmaud_v2/` | MMAUD V2/V3 sessions (m300s1, m300s2, m30s1, m30s2, p4s2): same pipeline, different place/day; domain transfer experiments. |
| `experiments/antiuav_fusion/` | **Drone detection with Anti-UAV RGB-T visible + thermal camera fusion** (main experiment of the TUSAŞ project): label-free RGB→IR geometric alignment with sensync, ResNet-18 detection models (IR only, early/mid/late fusion, RGB auxiliary target, neighbouring frame). Summary (in Turkish): `YAPILANLAR.md`; tables: `RESULTS_v1.md`, `RESULTS_v2.md`. |
| `experiments/radar_learn/` | Scripts for the experiment on learning from radar features (`build.py`, `evaluate.py`). |
| `model/` | Trained drone detector `drone_cnn.pt`, inference (`run_model.py`), training (`train_final.py`), model note (`model/README.md`) and demo video. |

## Anti-UAV RGB-T camera fusion (`experiments/antiuav_fusion/YAPILANLAR.md`)

- New sensync module `align/image_map.py`: RGB→IR mapping (RANSAC, model type selected by CV), tracking of a time-varying offset, **label-free self-calibration**; 18 tests.
- Alignment (official test, IR pixels): plain resizing 45.9 px → label-free self-calibration + causal tracking, with real detectors, 5.3 px.
- Detection (official test, 28,511 frames, AP50): IR only 0.896; mid fusion 0.906; **mid fusion + RGB's own label 0.909** (0.918 with ideal alignment). Early fusion / neighbouring frame reduces the false alarm rate from 12.9% to 9.9%.

## sensync: main measured results (`sensync/FINDINGS.md`)

- **MMAUD V1 radar timing:** `radar_enhance_pcl` accumulates points for ~3.5 s; after a GT-free correction based on point age, the remaining offset is +0.4 s (raw +0.9/+1.7 s), inliers 573→736/736, 547→720/856.
- **OctoSense (real recording, stated to be synchronised):** IMU → event activity +16 ms, peak_r 0.96; injected offsets of +0.37 / −1.2 / +2.5 / −6.0 s were recovered with ±3 ms error.
- **MM-AntiUAV (multi-target thermal):** detector F1 0.88–0.96; with tracker settings σ=3 px / coast=1 s, mean IDF1 on held-out videos 0.67→0.81.
- **Clock drift (synthetic stress):** median end-point error on cameras 29.6 ms (drift off) → 7.4 ms; 6.5 ms when re-measured (the ≤5 ms target was not met). 0 false accepts in the 8 old scenarios.
- 111 tests passed in total (FINDINGS Step 8.6).

## MMAUD image + radar experiments

**Radar ↔ GT alignment** (`experiments/mmaud_v1/align_radar.json`, median 3D error, m; raw time → point-age correction):

| Sequence | Raw | Age-corrected |
|---|---|---|
| Avata | 0.185 | 0.101 |
| M300 | 0.422 | 0.234 |
| Mavic2 | 0.147 | 0.134 |
| Mavic3 | 0.266 | 0.217 |
| Pham4 | 0.294 | 0.216 |

**Radar-only track, median 3D error (m)**, sensync time alignment vs raw time (`experiments/mmaud_v1/track_results.json`):
Avata 0.113 / 0.515; M300 0.263 / 0.878; Mavic2 0.088 / 0.298; Mavic3 0.292 / 0.917; Pham4 0.199 / 0.755.

**Detection (AP, `model/README.md`):**

| Setting | Detection AP |
|---|---|
| V1, leave-one-sequence-out, image only | 0.509 (mean of 5 sequences) |
| V1, same + radar fusion (sensync time) | 0.544; on frames with radar 0.390 → 0.553 |
| Trained on V1 only, tested on V2/V3 (different place and day) | 0.17–0.32 (image); radar fusion improves it in 4/4 sessions with radar |
| Trained on V1 + the other V2 sessions, tested on m300s1 / m300s2 | 0.27 / 0.31 (0.17 / 0.18 with V1 only) |

Detailed numbers: `experiments/mmaud_v1/*_results*.json`, `experiments/mmaud_v2/det_v2_A.json`, `track_v2_*.json`, `cls_results*.json`.

Note: the ground-truth columns (`gt_x`, `gt_y`, `gt_z`) were removed from the `track_*.csv` files because of the dataset licence; the frame labels generated from GT (`lab_*.json`, `labels_*.json`) are not in the repository and can be regenerated with `make_labels.py` / `v2_cam.py`.

## Trained model (`model/`)

A small CNN (5 convolution layers, 65,554 parameters, 270 KB); the input is a 32×32 crop = BGR + a frame-difference channel. Candidates come from a classical
stage (black-hat + static background subtraction + frame difference), the CNN scores them, the best candidate above 0.5 in a frame is the detection, and a constant-velocity Kalman filter tracks it and forecasts 1 s ahead.
Training: 81,945 crops, 9,834 drones (5 MMAUD V1 sequences + 5 V2/V3 sessions), CPU, 6 epochs. This final model has no held-out test of its own; the APs above come from the validation runs.
Limitations: distant (<5 px) drones are not detected; the model does not classify drone type. `model/demo_out/demo_pham4.mp4` is a demonstration on training data (Pham4), not a test result.

## Running

```bash
pip install -e sensync            # numpy, scipy, ... (see sensync/pyproject.toml)
python -m pytest sensync/tests -q # sensync tests (~5 min)
python model/run_model.py <frames_dir>   # frame file names = timestamps in seconds -> detections.csv, demo.mp4
```

The scripts under `experiments/` expect the MMAUD data and intermediate files (`data/`, `imgL/`, `cand_*.npz` etc.); some scripts
contain absolute paths from the author's working environment (`/home/claude/...`), so adjust them to your own setup.

## Dataset

**The MMAUD dataset (images, radar, rosbags, Leica ground truth) is NOT in this repository.** Under its licence it may be used only for
academic research; obtain the data from its authors. The experiment results and demo visuals in this repository are derived from that data and
are shared within the same academic research scope.

## Licence

No licence has been chosen yet.

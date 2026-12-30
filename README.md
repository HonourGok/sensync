# sensync: a sensor fusion toolkit for detecting, classifying and locating air targets

sensync takes recordings from different sensors, brings them to a common time and a common view, and fuses them. It was written from scratch for this project and is not tied
to a sensor type: thermal and visible cameras, radar, LiDAR and event cameras have been used with it or with the experiments built around it.

**What the toolkit does, and how well** (real recordings)

| Step | Result |
|---|---|
| Time alignment: finds the clock offset between sensors from the target's own motion | known offsets of up to 6 s recovered with ±3 ms error (OctoSense) |
| Radar track after time alignment | median 3D error 0.67 m → **0.19 m**, mean of five MMAUD flights |
| Camera alignment without labels | error 45.9 px → **5.3 px** (Anti-UAV) |

**What fusion brings**

| Part | Sensors, data | All sensors working: best single sensor → fusion | When a sensor breaks |
|---|---|---|---|
| [1. Detection](#1-detection-thermal--visible-camera) | thermal + visible camera, Anti-UAV | AP50 0.896 → **0.909** | wrong boxes 0.123 (ordinary fusion) → **0.048** |
| [2. Classification, drone or bird](#2-classification-drone-or-bird) | thermal + visible camera, AVID | found and named right 0.743 → **0.769** (within the uncertainty) | 0.51 (one camera) → **0.70** |
| [3. Localisation in 3D](#3-localisation-in-3d-two-lidars-radar-and-camera) | 2 LiDARs + radar + camera, MMAUD | located within 1 m 0.508 → **0.992** | wrong positions 0.104 (no self check) → **0.028** |

Every part is also tested with sensors broken on purpose, because in the field a camera can be blinded, freeze or be knocked out of position.

I found no public dataset that has all of these sensors together with drone and bird labels, so each part uses the data that fits it. The parts have separate models,
and their numbers must not be compared with each other. Plans of the fusion experiments were written before the runs, and expectations that failed are reported.

![Live demo: faults are injected while the system runs](docs/demo.gif)

*Orange: ordinary fusion. Green: this work (learned fusion plus a sensor health check). Boxes are computed live and no labels are
used while the system runs. The clips were chosen to illustrate the faults; the measurements are below. Frames: Anti-UAV RGB-T dataset (CC BY-NC 4.0).*

## 1. Detection: thermal + visible camera

Mean over 12 synthetic sensor faults, on 81 official test sequences (4,227 frames) that were not looked at during development:

| Method | Drone located in the thermal image ↑ | Drone located in at least one camera ↑ | Wrong box ↓ |
|---|---|---|---|
| Ordinary mid fusion | 0.782 | 0.824 | 0.123 |
| Rule: take the detector with the highest score | 0.712 | 0.850 | 0.104 |
| Hand-written health check + the same rule | 0.747 | 0.898 | 0.045 |
| **Learned fusion** (planned test) | **0.799** | **0.874** | **0.048** |
| Learned fusion + health check (exploratory, used in the demo) | 0.836 | 0.903 | 0.039 |

- The learned model **halves the wrong boxes** of the highest-score rule and locates the drone more often, while matching ordinary
  fusion when both cameras are healthy (difference −0.001, 95% CI −0.009 to +0.007).
- The success criteria were [written down before training](experiments/robust_fusion/learned/PROTOCOL.md) (in Turkish).
  Four of the five were met. The one that failed is reported too, see [Limitations](#limitations).
- The complete system runs at about 70 ms per frame on a 4-core CPU, without a GPU.

### How it works

1. **Label-free camera alignment.** The two cameras have different lenses and zoom, so their pixels do not match. sensync
   calibrates them from the detections of the drone itself, without labels: the error drops from 45.9 px (plain resizing) to 5.3 px.
2. **Fusion that has seen faults in training.** A two-stream ResNet-18 network estimates how reliable each camera is, corrects
   the remaining misalignment locally, and weights the features accordingly.
3. **Sensor health check.** A frozen or signal-less camera is recognised from simple image statistics, and the other camera takes over.
4. **A fault benchmark.** 12 faults, 4 of them never shown in training, a fixed test plan, and confidence intervals computed over recordings.
5. **sensync**, a sensor-agnostic Python package for time alignment, spatial alignment, tracking and label generation, also
   applied to camera + radar data (MMAUD).

```mermaid
flowchart LR
  IR[Thermal camera] --> H{Health check}
  RGB[Visible camera] --> A[Label-free alignment<br/>sensync]
  RGB --> H
  A --> F[Learned fusion<br/>reliability + local alignment]
  IR --> F
  H -- both alive --> F
  H -- one frozen or no signal --> S[Detector of the<br/>other camera]
  F --> O[Drone box + confidence]
  S --> O
```

### Results per fault

Each cell: drone located in at least one camera / wrong box. Same 81 sequences.

| Condition | Ordinary fusion | Highest-score rule | Learned fusion | Learned + health check |
|---|---|---|---|---|
| Both cameras healthy | 0.924 / 0.066 | 0.941 / 0.045 | 0.935 / 0.026 | 0.942 / 0.036 |
| Thermal: no signal | 0.835 / 0.047 | 0.869 / 0.017 | 0.843 / 0.022 | 0.873 / 0.018 |
| Thermal: noise | 0.883 / 0.117 | 0.894 / 0.095 | 0.911 / 0.031 | 0.919 / 0.047 |
| Thermal: blur | 0.840 / 0.036 | 0.877 / 0.017 | 0.891 / 0.019 | 0.907 / 0.031 |
| Thermal: frozen | 0.296 / 0.678 | 0.450 / 0.537 | 0.874 / 0.035 | 0.890 / 0.021 |
| Thermal: low contrast \* | 0.748 / 0.041 | 0.902 / 0.015 | 0.885 / 0.018 | 0.904 / 0.031 |
| Thermal: stripes \* | 0.887 / 0.051 | 0.920 / 0.025 | 0.901 / 0.021 | 0.915 / 0.031 |
| Visible: no signal | 0.898 / 0.097 | 0.896 / 0.074 | 0.887 / 0.028 | 0.890 / 0.061 |
| Visible: blur | 0.900 / 0.074 | 0.896 / 0.059 | 0.893 / 0.037 | 0.901 / 0.052 |
| Visible: frozen | 0.896 / 0.095 | 0.762 / 0.234 | 0.694 / 0.288 | 0.900 / 0.057 |
| Visible: camera shifted | 0.909 / 0.081 | 0.937 / 0.049 | 0.928 / 0.029 | 0.938 / 0.041 |
| Visible: fog \* | 0.897 / 0.081 | 0.895 / 0.059 | 0.885 / 0.020 | 0.894 / 0.034 |
| Visible: motion blur \* | 0.905 / 0.072 | 0.904 / 0.063 | 0.897 / 0.032 | 0.904 / 0.049 |

\* Fault type never used in training. A box counts as located when its centre is within 10 thermal pixels of the target. All numbers:
[results.md](experiments/robust_fusion/learned/results/results.md); summary in Turkish: [OZET.md](experiments/robust_fusion/learned/results/OZET.md).

### Without faults: does fusion help at all?

Official test, 28,511 frames, AP50, alignment without labels:

| Thermal only | Early fusion | Mid fusion | Mid fusion + visible camera's own labels | The same with ideal alignment |
|---|---|---|---|---|
| 0.896 | 0.898 | 0.906 | **0.909** | 0.918 |

Details (in Turkish): [YAPILANLAR.md](experiments/antiuav_fusion/YAPILANLAR.md).

## 2. Classification: drone or bird

115 thermal + visible videos ([AVID](https://huggingface.co/datasets/Dharini24/AVID)). The score counts a video frame only if the target is found **and** named correctly.

**First, the test itself had to be repaired.** Drones and birds were filmed at different places, so on the official split a classifier that sees only a strip of ground,
without any target, reaches a perfect 1.000. All results here use test places that were never seen in training.

The experiment was trained twice in different ways (A: GPU, whole frames; B: CPU, crops). Each cell: A / B.

| Condition | Visible only | Thermal only | **Plain fusion, trained with faults** | Attention fusion (planned) | Attention fusion + hand-over |
|---|---|---|---|---|---|
| Both cameras fine | 0.743 / 0.718 | 0.715 / 0.685 | **0.769** / 0.754 | 0.743 / 0.738 | 0.762 / **0.758** |
| Visible camera broken (9 faults) | 0.275 / 0.291 | **0.715** / 0.685 | 0.705 / **0.710** | 0.713 / 0.691 | 0.710 / 0.689 |
| Thermal camera broken (9 faults) | **0.743** / **0.718** | 0.313 / 0.324 | 0.699 / 0.710 | 0.671 / 0.677 | 0.727 / 0.715 |
| Mean of the 18 faults | 0.509 / 0.505 | 0.514 / 0.504 | 0.702 / **0.710** | 0.692 / 0.684 | **0.719** / 0.702 |

- **Fusion survives whichever camera breaks; a single camera does not** (+0.19 to +0.21 over the 18 faults, every 95% interval above zero, in both runs).
- **The simple method is enough.** The planned attention model did not beat plain fusion trained on the same faults. Seeing broken sensors in training is what matters here.
- With both cameras fine, the lead of fusion over the best camera (+0.03 to +0.04) is within the uncertainty.
- Handing the decision to the healthy camera's own model looked good in run A. Its test on run B, fixed beforehand, was **not passed** (it did not beat plain fusion).
- The system may answer "not sure". With a promised error of 10%, wrong answers stay at or below 11.3% in all 19 conditions with hand-over (plain fusion: 13.5%). A frozen
  visible camera on its own gives up to 40%.

Method, all tables and limits: [`experiments/avid_fusion/`](experiments/avid_fusion).

## 3. Localisation in 3D: two LiDARs, radar and camera

The same question in 3D, on real recordings with surveyed ground truth ([MMAUD](https://huggingface.co/datasets/Yuan-Shenghai/MMAUD), five flights). One tracker
works with any subset of the sensors; everything it learns comes from the other four flights.

![When each sensor had the drone within 1 m](docs/four_sensors.png)

*One of the flights. White: no ground truth in that interval.*

| Mean over five flights | Best single sensor | Four sensors, plain Kalman filter | Four sensors, learned reliability |
|---|---|---|---|
| Time located within 1 m ↑ | 0.508 | 0.959 | **0.992** |
| Time tracked but more than 1 m off ↓ | | 0.039 | **0.003** |

- When one sensor breaks during the flight (24 cases), a self check that compares sensors in pairs cuts wrong positions from 10.4% to 2.8% and repairs
  moved sensors in flight. The gain in time located (+0.03) stayed below the +0.05 that had been expected.
- A 90% error radius learned on small drones held on four flights and **failed on the largest drone (41%)**. Such guarantees do not transfer to a new target size by themselves.

Method, all tables and limits: [`experiments/multi_sensor/`](experiments/multi_sensor).

## Limitations

Part 1 (the limits of parts 2 and 3 are listed in their folders):

- **The new network modules did not improve localisation in the thermal image.** The same network trained on the same faults without them reaches 0.797
  against 0.799 (criterion H4, not met). That gain comes from training on faults. The modules do reduce wrong boxes (0.093 to 0.048).
- The gain in "located in at least one camera" over the highest-score rule comes from the frozen thermal camera. Without that fault the learned
  model alone is slightly behind the rule (−0.012), and on the four unseen faults as well (−0.013). The gain in the thermal image remains in both cases.
- When the visible camera freezes, the learned model alone still gives 28.8% wrong boxes; the health check brings this down to 5.7%.
- The combination with the health check was tried after the test results had been seen, so it needs confirmation on new data.
- The faults are synthetic in all three parts. Part 1 has 10 test recordings, no real night scenes, and short training (about 1.5 to 2 epochs).

Next steps: really degraded recordings, a comparison with a published fusion method, and one recording campaign with all sensors, drones and birds.

## Running

```bash
pip install -e sensync                      # numpy, scipy, pyyaml, pillow
python -m pytest sensync/tests -q           # about 4 minutes

cd experiments/robust_fusion                # live demo: break a camera from the browser
pip install -r requirements.txt
python export_ov.py WEIGHTS                 # .pt -> OpenVINO
python learned/export_ov.py full_s0.pt WEIGHTS
python demo.py --prep DEMO_DATA --weights WEIGHTS    # http://127.0.0.1:8080
```

The trained fusion weights and the image data are not in the repository because of their size. The data is public
([CornBac0n/Anti-UAV-RGBT](https://huggingface.co/datasets/CornBac0n/Anti-UAV-RGBT)); preparation and training are described in
[antiuav_fusion](experiments/antiuav_fusion/YAPILANLAR.md) and [robust_fusion](experiments/robust_fusion/README.md) (both in Turkish).

## Repository map

| Folder | Contents |
|---|---|
| [`experiments/robust_fusion/`](experiments/robust_fusion) | Fault benchmark, health check, learned fusion (`learned/`), live demo |
| [`experiments/antiuav_fusion/`](experiments/antiuav_fusion) | Thermal + visible fusion: alignment, training, comparison of fusion types |
| [`sensync/`](sensync) | The alignment, tracking and labelling package, with tests; measurements in [FINDINGS.md](sensync/FINDINGS.md) |
| [`experiments/avid_fusion/`](experiments/avid_fusion) | Drone or bird: place-disjoint test, fusion under faults, hand-over, "not sure" |
| [`experiments/multi_sensor/`](experiments/multi_sensor) | Two LiDARs + radar + camera: 3D tracking, self check, error radius |
| [`experiments/mmaud_v1/`](experiments/mmaud_v1), [`mmaud_v2/`](experiments/mmaud_v2) | Camera + radar detection, tracking and 1 s ahead forecasting on MMAUD |
| [`experiments/radar_learn/`](experiments/radar_learn) | Learning from radar features |
| [`model/`](model) | Small drone detector (65,554 parameters) with weights and a run script |

## Earlier work: other sensors

<details>
<summary><b>sensync package: main measurements</b></summary>

- **MMAUD V1 radar timing:** `radar_enhance_pcl` accumulates points for ~3.5 s; after a GT-free correction based on point age, the remaining offset is +0.4 s (raw +0.9/+1.7 s), inliers 573→736/736, 547→720/856.
- **OctoSense (real recording, stated to be synchronised):** IMU → event activity +16 ms, peak_r 0.96; injected offsets of +0.37 / −1.2 / +2.5 / −6.0 s were recovered with ±3 ms error.
- **MM-AntiUAV (multi-target thermal):** detector F1 0.88–0.96; with tracker settings σ=3 px / coast=1 s, mean IDF1 on held-out videos 0.67→0.81.
- **Clock drift (synthetic stress):** median end-point error on cameras 29.6 ms (drift off) → 7.4 ms; 6.5 ms when re-measured (the ≤5 ms target was not met). 0 false accepts in the 8 old scenarios.

</details>

<details>
<summary><b>Camera + radar on MMAUD</b></summary>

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

</details>

<details>
<summary><b>Small drone detector in <code>model/</code></b></summary>

A small CNN (5 convolution layers, 65,554 parameters, 270 KB); the input is a 32×32 crop = BGR + a frame-difference channel. Candidates come from a classical
stage (black-hat + static background subtraction + frame difference), the CNN scores them, the best candidate above 0.5 in a frame is the detection, and a constant-velocity Kalman filter tracks it and forecasts 1 s ahead.
Training: 81,945 crops, 9,834 drones (5 MMAUD V1 sequences + 5 V2/V3 sessions), CPU, 6 epochs. This final model has no held-out test of its own; the APs above come from the validation runs.
Limitations: distant (<5 px) drones are not detected; the model does not classify drone type. `model/demo_out/demo_pham4.mp4` is a demonstration on training data (Pham4), not a test result.

Run: `python model/run_model.py <frames_dir>` (frame file names = timestamps in seconds; writes `detections.csv` and `demo.mp4`).

</details>

The scripts under `experiments/mmaud_*` expect the MMAUD data and intermediate files, and some contain absolute paths from the
author's working environment, so adjust them to your own setup.

## Data and licence

- **Anti-UAV RGB-T** (Jiang et al., [arXiv:2101.08466](https://arxiv.org/abs/2101.08466)), CC BY-NC 4.0. Only the demo frames above are included.
- **AVID** ([arXiv:2610.40949](https://arxiv.org/abs/2610.40949)) is not in this repository; `experiments/avid_fusion/fetch.py` downloads it.
- **MMAUD** is licensed for academic research only and is **not** in this repository; obtain it from its authors. The results and demo
  visuals derived from it are shared within the same academic research scope.
- No licence has been chosen yet for the code.

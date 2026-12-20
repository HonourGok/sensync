# Drone detector + tracker (MMAUD, image; radar fusion in mmaud_fusion/)

**Model:** `drone_cnn.pt` — small CNN (5 conv layers, 65,554 parameters, 270 KB), input 32×32 crop = BGR + frame-difference channel.
Candidates come from a classical stage (black-hat with static-background removal + frame difference); the CNN scores them, the best one
per frame above 0.5 is the detection, a constant-velocity Kalman filter tracks it and extrapolates 1 s ahead.

**Training data (all labelled data):** 81,945 crops, 9,834 drones, from MMAUD V1 (5 sequences) + V2/V3 (5 sessions); labels generated
with sensync (Leica GT → time/space alignment → projection into the fisheye camera). CPU training, 6 epochs, ~10 min.

**Expected accuracy — from validation runs where the test recording was NOT in training (this final model has no held-out test itself):**
| Setting | Detection AP |
|---|---|
| V1, leave-one-sequence-out, image only | 0.509 (5-seq mean) |
| V1, same + radar fusion (sensync time) | 0.544; on frames with radar 0.390 → 0.553 |
| Trained on V1 only → tested on V2/V3 (other site and day) | 0.17–0.32 (image), radar fusion raises it in 4/4 sessions with radar |
| Trained on V1 + other V2 sessions → tested on m300s1 / m300s2 | 0.27 / 0.31 (vs 0.17 / 0.18 with V1 only) |

**Limits:** distant drones (<5 px) are not detected; the image-only tracker locks onto clutter when the detector is poor
(V2 with the V1-only model); drone type classification is not part of the model (not valid on this data — see results doc).

**Run:** `python run_model.py <frames_dir> --out out/` (file names = timestamps in seconds) → `detections.csv`, `demo.mp4`.
The demo video (Pham4, 60–100 s) is from training data: it shows how the system works, it is not a test result.

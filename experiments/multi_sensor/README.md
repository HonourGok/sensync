# Four-sensor 3D drone tracking (MMAUD V1)

Two LiDARs, a radar and a camera, one tracker, any subset of them. Plan and expectations were written before the runs: [PLAN.md](PLAN.md) (Turkish).
All tables: [results.md](results.md).

What is learned (sensor transforms, clock lags, candidate reliability, radius limits) always comes from the **other four flights**.
Settings were chosen on Avata and Mavic2 only; M300, Mavic3 and Pham4 were run once the method was fixed.

## Findings
1. **The sensors complement each other instead of repeating each other.** The best single sensor has the drone within 1 m for 53-68 % of a flight, the four
   together for 98.5-99.7 %. The two LiDARs alone already reach 98.1-99.5 %: one looks up, the other around, and they almost never see the drone together.
   Radar and camera matter when a LiDAR is lost: without the Livox Avia, adding them to the Mid-360 raises 0.51 to 0.80.
2. **Learned reliability** removes most wrong positions of the plain Kalman filter (3.9 % to 0.3 % of the time).
3. **Self check.** Sensors are compared in pairs and a third one decides who is wrong. Over 24 sensor faults, wrong positions fall from 10.4 % to 2.8 %;
   time located rises only from 0.869 to 0.897, **less than the +0.05 expected**. A moved Mid-360 stays the weak case (24 % wrong): only the camera can witness against it.
4. **A 90 % error radius learned on small drones fails on a large one.** It kept its promise in 97-100 % of the time on four flights and in only **41 % on the M300**.
   That drone looks about twice as large to the LiDAR (1.1 m against 0.3-0.5 m), so the measured surface is farther from the surveyed point. Adding half the
   LiDAR-measured size to the radius gives 95 % on the M300 but 81 % on the Avata. This was tried after seeing the failure and is not a confirmed fix.

## Limits
Five flights at one place, one drone in the air. Faults are synthetic. Every second LiDAR sweep was used. Readings are placed at their measurement time,
so the delay of the radar (it accumulates about 3.5 s of points) is not part of the score. The camera input is the image track of `../mmaud_v1`, whose clock
lag was calibrated on the same flight. Drone type is not classified: with one flight per type, type and recording cannot be told apart.

## Run
```bash
pip install numpy scipy scikit-learn pytest
python -m pytest test_multi.py
python fetch.py DATA                                   # about 6 GB, 12 minutes
for s in Avata M300 Mavic2 Mavic3 Pham4; do python radar.py DATA CAND $s; python lidar.py DATA CAND livox_avia $s; python lidar.py DATA CAND lidar_360 $s; done
python run.py DATA CAND DATA/_git RUNS                 # about 4 minutes on 4 cores
python report.py RUNS CAND
```

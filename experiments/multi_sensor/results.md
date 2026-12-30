## Time the drone is located within 1 m (share of ALL time with ground truth, healthy sensors)

| | Avata | M300 | Mavic2 | Mavic3 | Pham4 | mean | mean of the 3 untouched flights |
|---|---|---|---|---|---|---|---|
| Livox Avia alone, plain | 0.639 | 0.479 | 0.321 | 0.531 | 0.543 | **0.503** | 0.518 |
| Livox Avia alone, learned | 0.637 | 0.474 | 0.320 | 0.525 | 0.549 | **0.501** | 0.516 |
| Mid-360 alone, plain | 0.367 | 0.466 | 0.560 | 0.473 | 0.468 | **0.467** | 0.469 |
| Mid-360 alone, learned | 0.369 | 0.541 | 0.682 | 0.483 | 0.465 | **0.508** | 0.496 |
| radar alone, plain | 0.206 | 0.297 | 0.179 | 0.257 | 0.328 | **0.254** | 0.294 |
| radar alone, learned | 0.201 | 0.295 | 0.179 | 0.269 | 0.328 | **0.254** | 0.297 |
| two LiDARs, learned | 0.994 | 0.994 | 0.981 | 0.985 | 0.995 | **0.990** | 0.991 |
| radar + camera, learned | 0.211 | 0.309 | 0.185 | 0.289 | 0.356 | **0.270** | 0.318 |
| no Livox Avia, learned | 0.602 | 0.874 | 0.888 | 0.794 | 0.850 | **0.802** | 0.839 |
| no Mid-360, learned | 0.652 | 0.498 | 0.340 | 0.547 | 0.581 | **0.524** | 0.542 |
| four sensors, plain | 0.989 | 0.951 | 0.906 | 0.951 | 0.996 | **0.959** | 0.966 |
| four sensors, learned | 0.997 | 0.990 | 0.992 | 0.985 | 0.995 | **0.992** | 0.990 |
| four sensors, checked | 0.997 | 0.990 | 0.992 | 0.985 | 0.995 | **0.992** | 0.990 |

## Tracked but more than 1 m off (healthy sensors, four sensors)

| | Avata | M300 | Mavic2 | Mavic3 | Pham4 | mean | mean of the 3 untouched flights |
|---|---|---|---|---|---|---|---|
| plain | 0.009 | 0.049 | 0.091 | 0.046 | 0.000 | **0.039** | 0.032 |
| learned | 0.001 | 0.010 | 0.000 | 0.005 | 0.000 | **0.003** | 0.005 |
| checked | 0.001 | 0.010 | 0.000 | 0.005 | 0.000 | **0.003** | 0.005 |

## Median error, m (four sensors)

| | Avata | M300 | Mavic2 | Mavic3 | Pham4 | mean | mean of the 3 untouched flights |
|---|---|---|---|---|---|---|---|
| plain | 0.094 | 0.234 | 0.122 | 0.129 | 0.106 | **0.137** | 0.156 |
| learned | 0.089 | 0.204 | 0.101 | 0.111 | 0.097 | **0.120** | 0.137 |
| checked | 0.089 | 0.204 | 0.100 | 0.111 | 0.097 | **0.120** | 0.137 |

## One sensor breaks at 30 % of the flight: located within 1 m / tracked but wrong, after the fault, mean over flights

| fault | sensor | plain | learned | learned + self check |
|---|---|---|---|---|
| dropout | Livox Avia | 0.746 / 0.091 | 0.762 / 0.018 | 0.758 / 0.018 |
| dropout | Mid-360 | 0.569 / 0.049 | 0.570 / 0.014 | 0.569 / 0.014 |
| dropout | radar | 0.987 / 0.013 | 1.000 / 0.000 | 1.000 / 0.000 |
| dropout | camera | 0.979 / 0.020 | 0.995 / 0.001 | 0.995 / 0.001 |
| freeze | Livox Avia | 0.711 / 0.284 | 0.725 / 0.274 | 0.758 / 0.018 |
| freeze | Mid-360 | 0.557 / 0.442 | 0.564 / 0.435 | 0.573 / 0.015 |
| freeze | radar | 0.812 / 0.188 | 0.915 / 0.085 | 1.000 / 0.000 |
| freeze | camera | 0.950 / 0.049 | 0.987 / 0.012 | 0.995 / 0.001 |
| clock | Livox Avia | 0.977 / 0.023 | 0.990 / 0.010 | 0.984 / 0.012 |
| clock | Mid-360 | 0.979 / 0.021 | 0.989 / 0.010 | 0.989 / 0.009 |
| clock | radar | 0.984 / 0.016 | 0.993 / 0.007 | 0.993 / 0.007 |
| clock | camera | 0.987 / 0.013 | 0.999 / 0.001 | 0.994 / 0.003 |
| shift | Livox Avia | 0.658 / 0.342 | 0.655 / 0.345 | 0.917 / 0.054 |
| shift | Mid-360 | 0.550 / 0.450 | 0.552 / 0.448 | 0.561 / 0.241 |
| shift | radar | 0.870 / 0.130 | 0.896 / 0.104 | 0.994 / 0.006 |
| shift | camera | 0.950 / 0.049 | 0.979 / 0.020 | 1.000 / 0.000 |
| turn | Livox Avia | 0.794 / 0.206 | 0.768 / 0.232 | 0.874 / 0.049 |
| turn | Mid-360 | 0.668 / 0.332 | 0.611 / 0.389 | 0.592 / 0.208 |
| turn | radar | 0.936 / 0.064 | 0.935 / 0.065 | 0.981 / 0.019 |
| turn | camera | 0.867 / 0.129 | 0.980 / 0.019 | 0.997 / 0.003 |
| ghosts | Livox Avia | 0.987 / 0.013 | 1.000 / 0.000 | 1.000 / 0.000 |
| ghosts | Mid-360 | 0.987 / 0.013 | 1.000 / 0.000 | 0.999 / 0.000 |
| ghosts | radar | 0.987 / 0.013 | 1.000 / 0.000 | 1.000 / 0.000 |
| ghosts | camera | 0.978 / 0.022 | 0.998 / 0.002 | 0.996 / 0.001 |
| **mean** | | **0.853 / 0.124** | **0.869 / 0.104** | **0.897 / 0.028** |
| mean of the 3 untouched flights | | 0.871 / 0.108 | 0.876 / 0.101 | 0.908 / 0.027 |

## Radius promised to contain the drone in 90 % of the cases (limit learned on the other four flights)

| flight | condition | kept | median radius, m | LiDAR in the last second: kept, radius, share | radar only | camera or none |
|---|---|---|---|---|---|---|
| Avata | healthy | 0.996 | 0.35 | 1.00, 0.35, 1.00 | none | 1.00, 4.78, 0.00 |
| Avata | one sensor broken | 0.954 | 0.39 | 0.95, 0.38, 0.97 | 0.98, 0.74, 0.02 | 1.00, 6.82, 0.01 |
| M300 | healthy | 0.414 | 0.15 | 0.42, 0.15, 0.99 | 0.00, 1.12, 0.01 | 0.00, 2.14, 0.00 |
| M300 | one sensor broken | 0.374 | 0.15 | 0.36, 0.15, 0.95 | 0.57, 0.42, 0.04 | 0.82, 2.36, 0.01 |
| Mavic2 | healthy | 0.992 | 0.32 | 0.99, 0.32, 0.99 | none | 1.00, 5.22, 0.01 |
| Mavic2 | one sensor broken | 0.933 | 0.37 | 0.93, 0.36, 0.96 | 0.97, 0.61, 0.02 | 1.00, 5.78, 0.02 |
| Mavic3 | healthy | 0.987 | 0.33 | 0.99, 0.33, 1.00 | none | 1.00, 3.33, 0.00 |
| Mavic3 | one sensor broken | 0.933 | 0.34 | 0.93, 0.34, 0.94 | 0.87, 0.55, 0.03 | 0.96, 4.30, 0.03 |
| Pham4 | healthy | 0.972 | 0.27 | 0.97, 0.27, 1.00 | none | none |
| Pham4 | one sensor broken | 0.910 | 0.29 | 0.91, 0.28, 0.95 | 0.87, 0.46, 0.03 | 0.99, 4.48, 0.02 |

## EXPLORATORY, added after seeing the table above: the same with half the LiDAR-measured size of the target added to the radius

| flight | condition | kept | median radius, m | LiDAR in the last second: kept, radius, share | radar only | camera or none |
|---|---|---|---|---|---|---|
| Avata | healthy | 0.814 | 0.15 | 0.81, 0.15, 1.00 | none | 1.00, 4.52, 0.00 |
| Avata | one sensor broken | 0.698 | 0.15 | 0.69, 0.15, 0.97 | 0.97, 0.43, 0.02 | 1.00, 6.38, 0.01 |
| M300 | healthy | 0.951 | 0.56 | 0.96, 0.56, 0.99 | 0.00, 0.63, 0.01 | 0.00, 2.16, 0.00 |
| M300 | one sensor broken | 0.912 | 0.56 | 0.92, 0.56, 0.95 | 0.81, 0.70, 0.04 | 0.82, 2.68, 0.01 |
| Mavic2 | healthy | 0.978 | 0.39 | 0.98, 0.39, 0.99 | none | 1.00, 5.45, 0.01 |
| Mavic2 | one sensor broken | 0.914 | 0.39 | 0.91, 0.39, 0.96 | 0.96, 0.62, 0.02 | 1.00, 5.99, 0.02 |
| Mavic3 | healthy | 0.956 | 0.27 | 0.96, 0.27, 1.00 | none | 1.00, 3.31, 0.00 |
| Mavic3 | one sensor broken | 0.886 | 0.27 | 0.89, 0.27, 0.94 | 0.83, 0.41, 0.03 | 0.96, 4.20, 0.03 |
| Pham4 | healthy | 0.973 | 0.25 | 0.97, 0.25, 1.00 | none | none |
| Pham4 | one sensor broken | 0.895 | 0.25 | 0.89, 0.25, 0.95 | 0.86, 0.40, 0.03 | 0.99, 4.24, 0.02 |

## Expectations written before the run

- K1 (learned fusion beats the best single sensor on every flight): True {"Avata": [0.639, 0.997], "M300": [0.541, 0.99], "Mavic2": [0.682, 0.992], "Mavic3": [0.531, 0.985], "Pham4": [0.549, 0.995]}
- K2 (learned beats plain fusion on average): 0.959 -> 0.992
- K3 (self check at least +0.05 located under faults, at most -0.01 healthy): +0.027 faults, +0.000 healthy; wrong position 0.104 -> 0.028
- K4 (90 % radius keeps at least 85 % on every flight): False {'Avata': 0.996, 'M300': 0.414, 'Mavic2': 0.992, 'Mavic3': 0.987, 'Pham4': 0.972}

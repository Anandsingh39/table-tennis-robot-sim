# Game model flat_r2

Data: flat_round1, flat_round2 - 3740 points, 31245 training / 5467 held-out strokes (split by point). Ensemble of 8, 3x256, 161 epochs, 9 s on cuda.

| stroke outcome | class share (train) |
|---|---|
| continue | 96.9% |
| lose | 3.0% |
| opp_fault | 0.1% |

| held-out metric | model | baseline (class prior) |
|---|---|---|
| outcome log-loss | 0.064 | 0.147 |
| outcome accuracy | 97.7% | 96.8% |

Calibration of P(lose):

| predicted | strokes | mean predicted | observed |
|---|---|---|---|
| 0.0-0.2 | 5237 | 0.01 | 0.01 |
| 0.2-0.4 | 125 | 0.28 | 0.34 |
| 0.4-0.6 | 61 | 0.49 | 0.64 |
| 0.6-0.8 | 32 | 0.70 | 0.84 |
| 0.8-1.0 | 12 | 0.90 | 0.92 |

Next observation (continue strokes), RMSE in feature units:

| feature | model | baseline (std) |
|---|---|---|
| impact y | 0.445 | 0.706 |
| impact z | 0.333 | 0.533 |
| v_x | 0.111 | 0.151 |
| v_y | 0.245 | 0.541 |
| v_z | 0.103 | 0.130 |
| own rail | 0.027 | 0.502 |
| opp rail | 0.238 | 0.608 |
| time to contact | 0.089 | 0.107 |
| arm position 1 | 0.030 | 0.090 |
| arm position 2 | 0.047 | 0.059 |
| arm position 3 | 0.067 | 0.069 |
| arm position 4 | 0.032 | 0.118 |
| arm position 5 | 0.073 | 0.102 |
| arm position 6 | 0.032 | 0.114 |
| arm position 7 | 0.053 | 0.078 |
| arm velocity 1 | 0.107 | 0.257 |
| arm velocity 2 | 0.130 | 0.151 |
| arm velocity 3 | 0.354 | 0.390 |
| arm velocity 4 | 0.138 | 0.437 |
| arm velocity 5 | 0.131 | 0.195 |
| arm velocity 6 | 0.038 | 0.096 |
| arm velocity 7 | 0.078 | 0.127 |
| own rail velocity | 0.089 | 0.595 |
| opponent rail velocity | 0.186 | 0.459 |
| recovery time | 0.005 | 0.099 |

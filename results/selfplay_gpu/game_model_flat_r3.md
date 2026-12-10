# Game model flat_r3

Data: flat_round1, flat_round2, flat_round3 - 5280 points, 42787 training / 7556 held-out strokes (split by point). Ensemble of 8, 3x256, 151 epochs, 12 s on cuda.

| stroke outcome | class share (train) |
|---|---|
| continue | 96.3% |
| lose | 3.6% |
| opp_fault | 0.1% |

| held-out metric | model | baseline (class prior) |
|---|---|---|
| outcome log-loss | 0.063 | 0.163 |
| outcome accuracy | 97.6% | 96.3% |

Calibration of P(lose):

| predicted | strokes | mean predicted | observed |
|---|---|---|---|
| 0.0-0.2 | 7071 | 0.01 | 0.00 |
| 0.2-0.4 | 224 | 0.29 | 0.30 |
| 0.4-0.6 | 151 | 0.49 | 0.54 |
| 0.6-0.8 | 67 | 0.69 | 0.76 |
| 0.8-1.0 | 43 | 0.90 | 0.93 |

Next observation (continue strokes), RMSE in feature units:

| feature | model | baseline (std) |
|---|---|---|
| impact y | 0.449 | 0.724 |
| impact z | 0.324 | 0.541 |
| v_x | 0.105 | 0.152 |
| v_y | 0.241 | 0.552 |
| v_z | 0.096 | 0.129 |
| own rail | 0.024 | 0.519 |
| opp rail | 0.222 | 0.611 |
| time to contact | 0.083 | 0.107 |
| arm position 1 | 0.029 | 0.091 |
| arm position 2 | 0.044 | 0.058 |
| arm position 3 | 0.069 | 0.070 |
| arm position 4 | 0.033 | 0.120 |
| arm position 5 | 0.071 | 0.101 |
| arm position 6 | 0.029 | 0.115 |
| arm position 7 | 0.054 | 0.079 |
| arm velocity 1 | 0.093 | 0.254 |
| arm velocity 2 | 0.116 | 0.141 |
| arm velocity 3 | 0.353 | 0.390 |
| arm velocity 4 | 0.141 | 0.440 |
| arm velocity 5 | 0.127 | 0.190 |
| arm velocity 6 | 0.037 | 0.095 |
| arm velocity 7 | 0.077 | 0.126 |
| own rail velocity | 0.086 | 0.580 |
| opponent rail velocity | 0.177 | 0.458 |
| recovery time | 0.005 | 0.099 |

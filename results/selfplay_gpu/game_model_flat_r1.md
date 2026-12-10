# Game model flat_r1

Data: flat_round1 - 2200 points, 19157 training / 3440 held-out strokes (split by point). Ensemble of 8, 3x256, 125 epochs, 4 s on cuda.

| stroke outcome | class share (train) |
|---|---|
| continue | 97.8% |
| lose | 2.1% |
| opp_fault | 0.1% |

| held-out metric | model | baseline (class prior) |
|---|---|---|
| outcome log-loss | 0.047 | 0.096 |
| outcome accuracy | 98.5% | 98.1% |

Calibration of P(lose):

| predicted | strokes | mean predicted | observed |
|---|---|---|---|
| 0.0-0.2 | 3373 | 0.01 | 0.01 |
| 0.2-0.4 | 34 | 0.27 | 0.47 |
| 0.4-0.6 | 21 | 0.49 | 0.52 |
| 0.6-0.8 | 8 | 0.71 | 0.88 |
| 0.8-1.0 | 4 | 0.94 | 0.75 |

Next observation (continue strokes), RMSE in feature units:

| feature | model | baseline (std) |
|---|---|---|
| impact y | 0.361 | 0.634 |
| impact z | 0.274 | 0.497 |
| v_x | 0.093 | 0.145 |
| v_y | 0.203 | 0.484 |
| v_z | 0.090 | 0.127 |
| own rail | 0.026 | 0.509 |
| opp rail | 0.248 | 0.568 |
| time to contact | 0.072 | 0.101 |
| arm position 1 | 0.029 | 0.092 |
| arm position 2 | 0.042 | 0.056 |
| arm position 3 | 0.068 | 0.069 |
| arm position 4 | 0.034 | 0.118 |
| arm position 5 | 0.073 | 0.103 |
| arm position 6 | 0.034 | 0.113 |
| arm position 7 | 0.049 | 0.076 |
| arm velocity 1 | 0.106 | 0.257 |
| arm velocity 2 | 0.125 | 0.147 |
| arm velocity 3 | 0.363 | 0.393 |
| arm velocity 4 | 0.158 | 0.433 |
| arm velocity 5 | 0.140 | 0.201 |
| arm velocity 6 | 0.043 | 0.095 |
| arm velocity 7 | 0.079 | 0.125 |
| own rail velocity | 0.093 | 0.596 |
| opponent rail velocity | 0.198 | 0.451 |
| recovery time | 0.006 | 0.096 |

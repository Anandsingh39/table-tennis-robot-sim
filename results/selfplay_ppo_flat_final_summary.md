# Full MuJoCo self-play evaluation: flat_final

Config: /home/anandchauhan/Documents/CourseProjects/config/selfplay_flat.yaml. Policy: results/selfplay_gpu/ppo_flat_r3_s1/policy_best.pt. 200 requested points per match; seeds start at 9000000; sides alternate; cap 30 hits.

Execution errors and time limits are separate from game draws. Score is (wins + half draws) / requested points. Any error or unknown outcome makes a checkpoint ineligible for selection. These are full simulator results.

| Match | Wins | Losses | Draws | Errors | Truncated | Score | Mean hits |
|---|---|---|---|---|---|---|---|
| PPO vs cooperative | 159 | 0 | 41 | 0 | 0 | 0.897 | 9.1 |
| PPO vs random | 170 | 23 | 7 | 0 | 0 | 0.868 | 9.0 |
| PPO vs CEM (legacy strategy) | 173 | 1 | 26 | 0 | 0 | 0.930 | 10.6 |
| cooperative vs cooperative | 0 | 0 | 200 | 0 | 0 | 0.500 | 30.0 |

MPC diagnostics:

- PPO vs cooperative: MPC solves converged with the exact impact / total: 50334 / 62295 (80.8%); failed solves: best-effort swing executed / best effort not used (exact plan running) / best effort also failed (current plan kept): 1898 / 4 / 10059; failed-solve IPOPT status: Infeasible_Problem_Detected: 11958, Maximum_Iterations_Exceeded: 3; executed best-effort swings, planned miss median / p95: paddle centre [mm], normal [deg], speed [m/s]: 348.5 / 386.2, 0.00 / 0.00, 0.000 / 0.000
- PPO vs random: MPC solves converged with the exact impact / total: 50690 / 58130 (87.2%); failed solves: best-effort swing executed / best effort not used (exact plan running) / best effort also failed (current plan kept): 1371 / 32 / 6037; failed-solve IPOPT status: Infeasible_Problem_Detected: 7430, Maximum_Iterations_Exceeded: 9, Restoration_Failed: 1; executed best-effort swings, planned miss median / p95: paddle centre [mm], normal [deg], speed [m/s]: 300.7 / 530.5, 0.00 / 0.00, 0.000 / 0.000
- PPO vs CEM (legacy strategy): MPC solves converged with the exact impact / total: 58825 / 63769 (92.2%); failed solves: best-effort swing executed / best effort not used (exact plan running) / best effort also failed (current plan kept): 771 / 1 / 4172; failed-solve IPOPT status: Infeasible_Problem_Detected: 4943, Maximum_Iterations_Exceeded: 1; executed best-effort swings, planned miss median / p95: paddle centre [mm], normal [deg], speed [m/s]: 335.5 / 372.2, 0.00 / 0.00, 0.000 / 0.000
- cooperative vs cooperative: MPC solves converged with the exact impact / total: 162261 / 162772 (99.7%); failed solves: best-effort swing executed / best effort not used (exact plan running) / best effort also failed (current plan kept): 0 / 0 / 511; failed-solve IPOPT status: Infeasible_Problem_Detected: 511

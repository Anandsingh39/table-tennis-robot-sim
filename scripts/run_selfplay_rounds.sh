#!/usr/bin/env bash
# Iterated model-based self-play (adaptive controller), unattended.
#   round k: collect full-MuJoCo points (round >= 2: with the previous round's best policy in the mix)
#            -> fit the game model on ALL rounds so far -> PPO with 3 seeds in parallel on the GPU
#            -> keep the seed whose best full-MuJoCo checkpoint scores highest.
#   end:     held-out final evaluation of the last round's best policy.
# Resumable: finished shards, models and PPO runs are skipped. Logs: results/selfplay_gpu/hq/*.log
#
#   nohup scripts/run_selfplay_rounds.sh > results/selfplay_gpu/hq/driver.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export MUJOCO_GL=egl PYTHONWARNINGS="ignore::UserWarning"

CFG=config/selfplay_adaptive_hq.yaml
OUT=results/selfplay_gpu
LOG=$OUT/hq
POINTS=(2200 1540 1540)          # round 1, 2, 3 (multiples of the 110-point shard)
SEEDS=(0 1 2)
FINAL_POINTS=200
mkdir -p "$LOG"

stamp() { date '+%F %T'; }
best_policy=""
data_args=()
for r in 1 2 3; do
  tag=hq_round$r
  echo "[$(stamp)] round $r: collect ${POINTS[r-1]} points (policy: ${best_policy:-none})"
  python scripts/collect_transitions.py --config "$CFG" --points "${POINTS[r-1]}" --tag "$tag" \
      ${best_policy:+--policy "$best_policy"} >> "$LOG/collect_r$r.log" 2>&1
  data_args+=(--data "$tag")

  model=$OUT/game_model_hq_r$r.pt
  if [[ ! -f $model ]]; then
    echo "[$(stamp)] round $r: fit game model on data rounds 1..$r"
    python scripts/train_game_model.py --config "$CFG" "${data_args[@]}" --tag "hq_r$r" > "$LOG/model_r$r.log" 2>&1
  fi

  echo "[$(stamp)] round $r: PPO seeds ${SEEDS[*]} in parallel"
  pids=()
  for s in "${SEEDS[@]}"; do
    if [[ -f $OUT/ppo_hq_r${r}_s$s/policy.pt && -f $OUT/ppo_hq_r${r}_s$s/history.json ]] && \
       grep -q '"done": true' "$LOG/ppo_r${r}_s$s.done" 2>/dev/null; then continue; fi
    ( python scripts/train_selfplay_ppo.py --config "$CFG" --model "$model" --tag "hq_r${r}_s$s" --seed "$s" \
        > "$LOG/ppo_r${r}_s$s.log" 2>&1 && echo '{"done": true}' > "$LOG/ppo_r${r}_s$s.done" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done

  best_policy=$(python - "$OUT" "$r" "${SEEDS[@]}" <<'EOF'
import json, sys
from pathlib import Path
out, r, seeds = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
scores = {}
for s in seeds:
    f = out / f"ppo_hq_r{r}_s{s}" / "best_full_evaluation.json"
    if f.exists():
        scores[s] = json.loads(f.read_text())["score"]
if not scores:
    sys.exit(f"round {r}: no seed produced a full-MuJoCo-validated checkpoint")
best = max(scores, key=scores.get)
print(out / f"ppo_hq_r{r}_s{best}" / "policy_best.pt")
print(f"round {r} seed scores {scores} -> seed {best}", file=sys.stderr)
EOF
)
  echo "[$(stamp)] round $r: best policy $best_policy"
done

echo "[$(stamp)] final held-out evaluation: $FINAL_POINTS points per opponent"
python scripts/eval_selfplay_ppo.py --config "$CFG" --policy "$best_policy" --tag hq_final \
    --points "$FINAL_POINTS" --seed-start 9000000 > "$LOG/final_eval.log" 2>&1
echo "[$(stamp)] done"

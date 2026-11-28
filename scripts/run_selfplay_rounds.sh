#!/usr/bin/env bash
# Iterated model-based self-play, unattended.
#   round k: 1. collect full-MuJoCo points (round >= 2: the previous round's best policy joins the exploration mix)
#            2. fit the game model on ALL rounds so far
#            3. PPO with 3 seeds in parallel on the GPU (each keeps its best full-MuJoCo checkpoint)
#            4. keep the seed whose best checkpoint scored highest
#   end:     held-out final evaluation of the last round's best policy.
# Resumable: finished shards, game models and PPO seeds (marker file) are skipped.
#
#   nohup scripts/run_selfplay_rounds.sh config/selfplay_flat.yaml flat > results/selfplay_gpu/flat/driver.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export MUJOCO_GL=egl PYTHONWARNINGS="ignore::UserWarning"

CFG=${1:?usage: run_selfplay_rounds.sh CONFIG NAME}
NAME=${2:?usage: run_selfplay_rounds.sh CONFIG NAME}
OUT=results/selfplay_gpu
LOG=$OUT/$NAME
POINTS=(2200 1540 1540)          # points per round (multiples of the 110-point shard)
SEEDS=(0 1 2)
FINAL_POINTS=200                 # per opponent, held-out serve block
mkdir -p "$LOG"

stamp() { date '+%F %T'; }

best_seed_policy() {             # $1 = round: print the policy_best.pt of the seed with the highest full-MuJoCo score
  python - "$OUT" "$NAME" "$1" "${SEEDS[@]}" <<'EOF'
import json, sys
from pathlib import Path
out, name, r, seeds = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
scores = {}
for s in seeds:
    f = out / f"ppo_{name}_r{r}_s{s}" / "best_full_evaluation.json"
    if f.exists():
        scores[s] = json.loads(f.read_text())["score"]
if not scores:
    sys.exit(f"round {r}: no seed produced a full-MuJoCo-validated checkpoint")
best = max(scores, key=scores.get)
print(f"round {r} seed scores {scores} -> seed {best}", file=sys.stderr)
print(out / f"ppo_{name}_r{r}_s{best}" / "policy_best.pt")
EOF
}

policy=""
data_args=()
for r in 1 2 3; do
  echo "[$(stamp)] round $r: collect ${POINTS[r-1]} points (policy in mix: ${policy:-none})"
  python scripts/collect_transitions.py --config "$CFG" --points "${POINTS[r-1]}" --tag "${NAME}_round$r" \
      ${policy:+--policy "$policy"} >> "$LOG/collect_r$r.log" 2>&1
  data_args+=(--data "${NAME}_round$r")

  model=$OUT/game_model_${NAME}_r$r.pt
  if [[ ! -f $model ]]; then
    echo "[$(stamp)] round $r: fit game model on data rounds 1..$r"
    python scripts/train_game_model.py --config "$CFG" "${data_args[@]}" --tag "${NAME}_r$r" > "$LOG/model_r$r.log" 2>&1
  fi

  echo "[$(stamp)] round $r: PPO seeds ${SEEDS[*]} in parallel"
  pids=()
  for s in "${SEEDS[@]}"; do
    done_marker=$LOG/ppo_r${r}_s$s.done
    [[ -f $done_marker ]] && continue
    ( python scripts/train_selfplay_ppo.py --config "$CFG" --model "$model" --tag "${NAME}_r${r}_s$s" --seed "$s" \
        > "$LOG/ppo_r${r}_s$s.log" 2>&1 && touch "$done_marker" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done

  policy=$(best_seed_policy "$r")
  echo "[$(stamp)] round $r: best policy $policy"
done

echo "[$(stamp)] final held-out evaluation: $FINAL_POINTS points per opponent"
python scripts/eval_selfplay_ppo.py --config "$CFG" --policy "$policy" --tag "${NAME}_final" \
    --points "$FINAL_POINTS" --seed-start 9000000 > "$LOG/final_eval.log" 2>&1
echo "[$(stamp)] done"

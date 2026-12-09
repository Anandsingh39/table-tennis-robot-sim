"""Training curves of an iterated self-play run (scripts/run_selfplay_rounds.sh), drawn from the saved logs only.

Figures (results/selfplay_gpu/<name>/plots/):
  ppo_reward.png      mean point reward in the game model (+1 win / -1 loss / 0 draw, so reward = P(win) - P(loss))
                      vs each fixed opponent, and rally length (strokes per point), per round, best seed
  ppo_losses.png      PPO diagnostics per round and seed: policy loss, value loss, entropy, clip fraction
  full_mujoco.png     full-MuJoCo checkpoint score per round and seed ((wins + draws/2) / points; max 1)
  game_model.png      game-model validation loss per epoch and round (outcome cross-entropy, next-state NLL)

    python scripts/plot_selfplay_training.py --name flat
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt.config import RESULTS  # noqa: E402

OUT = RESULTS / "selfplay_gpu"
ROUNDS, SEEDS = (1, 2, 3), (0, 1, 2)
# categorical slots 1-3 of the reference palette, fixed order (never cycled); identity is also in legends/labels
C = ("#257de0", "#f47230", "#00b894")
OPPONENTS = (("cooperative", "vs cooperative"), ("random", "vs random"), ("snap0", "vs first snapshot"))
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SMOOTH = 50                          # iterations in the moving average of per-iteration diagnostics

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "legend.frameon": False, "figure.dpi": 150})


def ppo_history(name: str, r: int, s: int) -> list[dict]:
    """Per-iteration training log (history.json) of one PPO run: round r, seed s."""
    return json.loads((OUT / f"ppo_{name}_r{r}_s{s}" / "history.json").read_text())


def best_seed(name: str, r: int) -> int:
    """The seed run_selfplay_rounds.sh kept: highest best full-MuJoCo checkpoint score."""
    score = {s: json.loads((OUT / f"ppo_{name}_r{r}_s{s}" / "best_full_evaluation.json").read_text())["score"]
             for s in SEEDS}
    return max(score, key=score.get)


def smooth(y: np.ndarray, k: int = SMOOTH) -> np.ndarray:
    """Trailing moving average over the last k values (the first points average what exists so far)."""
    c = np.cumsum(np.insert(y, 0, 0.0))          # c[i] = sum of y[:i]
    i = np.arange(1, len(y) + 1)
    lo = np.maximum(i - k, 0)
    return (c[i] - c[lo]) / (i - lo)


def label_end(ax, x, y, text, color, y_text=None):
    """Direct label at a line's last point (y_text: label height, when spaced apart from neighbours)."""
    ax.plot(x[-1], y[-1], "o", ms=4, color=color)
    ax.annotate(text, (x[-1], y[-1]), xytext=(x[-1] + 0.02 * (x[-1] - x[0]), y[-1] if y_text is None else y_text),
                textcoords="data",
                va="center", fontsize=8, color=INK)


def spaced(values, gap: float) -> list[float]:
    """Label heights: the values, pushed apart (upwards first) until neighbours are at least `gap` apart."""
    order = np.argsort(values)
    out = np.array(values, float)
    for a, b in zip(order[:-1], order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out.tolist()


def fig_reward(name: str, out: Path) -> None:
    """ppo_reward.png: mean point reward P(win) − P(loss) in the game model and rally length vs iteration, per round
    (kept seed).
    """
    fig, axes = plt.subplots(2, len(ROUNDS), figsize=(12, 6.2), sharex=True, sharey="row")
    for j, r in enumerate(ROUNDS):
        s = best_seed(name, r)
        history = ppo_history(name, r, s)
        ends = []
        for (key, label), color in zip(OPPONENTS, C):
            rows = [h for h in history if (h.get("eval") or {}).get(key)]   # snapshots exist only after the first one
            it = np.array([h["it"] + 1 for h in rows])
            ev = [h["eval"][key] for h in rows]
            reward = np.array([e["win"] - e["loss"] for e in ev])
            strokes = np.array([e["strokes"] for e in ev])
            axes[0, j].plot(it, reward, color=color, label=label)
            axes[1, j].plot(it, strokes, color=color, label=label)
            ends.append((it, reward, label.replace("vs ", ""), color))
        for (it, reward, text, color), y_text in zip(ends, spaced([e[1][-1] for e in ends], gap=0.11)):
            label_end(axes[0, j], it, reward, text, color, y_text)
        axes[0, j].set_title(f"Round {r} (seed {s})", color=INK, loc="left")
        axes[0, j].axhline(0, color=MUTED, lw=1)
        axes[1, j].set_xlabel("PPO iteration")
    axes[0, 0].set_ylabel("mean point reward\nP(win) - P(loss)")
    axes[0, 0].set_ylim(-1.05, 1.05)
    axes[1, 0].set_ylabel("strokes per point\n(rally length)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("PPO in the learned game model: reward rises as the agent learns to win points; rallies get shorter",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "ppo_reward.png")
    plt.close(fig)


def fig_losses(name: str, out: Path) -> None:
    """ppo_losses.png: policy loss, value loss, entropy and clip fraction per round and seed."""
    keys = (("pg_loss", "policy loss"), ("v_loss", "value loss"), ("entropy", "policy entropy"),
            ("clip_frac", "clip fraction"))
    fig, axes = plt.subplots(len(keys), len(ROUNDS), figsize=(12, 9), sharex=True, sharey="row")
    for j, r in enumerate(ROUNDS):
        best = best_seed(name, r)
        for s, color in zip(SEEDS, C):
            h = ppo_history(name, r, s)
            it = np.array([row["it"] + 1 for row in h])
            for i, (key, _) in enumerate(keys):
                y = np.array([row[key] for row in h], float)
                axes[i, j].plot(it, y, color=color, lw=0.5, alpha=0.25)
                axes[i, j].plot(it, smooth(y), color=color, label=f"seed {s}" + (" (kept)" if s == best else ""))
        axes[0, j].set_title(f"Round {r}", color=INK, loc="left")
        axes[-1, j].set_xlabel("PPO iteration")
        axes[0, j].legend(fontsize=8, loc="upper right")
    for i, (_, label) in enumerate(keys):
        axes[i, 0].set_ylabel(label)
    fig.suptitle(f"PPO diagnostics (thin: per iteration, thick: {SMOOTH}-iteration moving average)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "ppo_losses.png")
    plt.close(fig)


def fig_full_mujoco(name: str, out: Path) -> None:
    """full_mujoco.png: full-simulator checkpoint score per round and seed (max 1, even 0.5)."""
    fig, axes = plt.subplots(1, len(ROUNDS), figsize=(12, 3.6), sharey=True)
    for j, r in enumerate(ROUNDS):
        best = best_seed(name, r)
        for s, color in zip(SEEDS, C):
            rows = [h for h in ppo_history(name, r, s) if h.get("full_evaluation")]
            it = np.array([h["it"] + 1 for h in rows])
            score = np.array([h["full_evaluation"]["score"] for h in rows], float)
            axes[j].plot(it, score, "-o", ms=5, color=color, label=f"seed {s}" + (" (kept)" if s == best else ""))
        axes[j].axhline(0.5, color=MUTED, lw=1)
        axes[j].set_title(f"Round {r}", color=INK, loc="left")
        axes[j].set_xlabel("PPO iteration")
        axes[j].legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("score (max 1, even = 0.5)")
    axes[0].set_ylim(0, 1.05)
    fig.suptitle("Full-MuJoCo checkpoints: 10 points each vs cooperative, random, legacy CEM "
                 "(score = (wins + draws/2) / points)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "full_mujoco.png")
    plt.close(fig)


def fig_game_model(name: str, out: Path) -> None:
    """game_model.png: held-out outcome cross-entropy and next-state NLL per epoch and round."""
    keys = (("val_ce", "outcome cross-entropy"), ("val_nll", "next-state negative log-likelihood"))
    fig, axes = plt.subplots(1, len(keys), figsize=(11, 3.6))
    for r, color in zip(ROUNDS, C):
        h = json.loads((OUT / f"game_model_{name}_r{r}_history.json").read_text())
        ep = np.array([row["epoch"] for row in h])
        for ax, (key, _) in zip(axes, keys):
            y = np.array([row[key] for row in h])
            ax.plot(ep, y, color=color, label=f"round {r} (data rounds 1-{r})")
            label_end(ax, ep, y, f"r{r}", color)
    for ax, (_, label) in zip(axes, keys):
        ax.set_title(f"held-out {label}", color=INK, loc="left")
        ax.set_xlabel("epoch")
    axes[0].legend(fontsize=8)
    fig.suptitle("Game model (8-member ensemble): validation loss on held-out points (early stopping)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "game_model.png")
    plt.close(fig)


def main() -> None:
    """CLI: draw all four figures for one run name into results/selfplay_gpu/<name>/plots/."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="flat", help="run name given to run_selfplay_rounds.sh")
    args = ap.parse_args()
    out = OUT / args.name / "plots"
    out.mkdir(parents=True, exist_ok=True)
    for make in (fig_reward, fig_losses, fig_full_mujoco, fig_game_model):
        make(args.name, out)
    print("wrote", *sorted(p.name for p in out.glob("*.png")), "to", out)


if __name__ == "__main__":
    main()

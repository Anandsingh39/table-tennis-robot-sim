"""Paired-seed MPC ablation: baseline, contact search, recovery, and their combination.

Uses real run_rally evaluations through two_robot_rally.py; no synthetic performance results.
Example: python scripts/compare_controllers.py --rallies 4 --max-hits 6 --workers 2
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from tt.config import REPO, RESULTS, load_config
from tt.evaluation import paired_comparison, write_json
import two_robot_rally as evaluator

VARIANTS = ("baseline", "contact", "recovery", "adaptive")


def variant_config(cfg, variant):
    """Copy of cfg with rally.adaptation set for one ablation: baseline, contact (search only), recovery
    (interruptible recovery only) or adaptive (both).
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown ablation {variant!r}")
    out = deepcopy(cfg)
    settings = out["rally"]["adaptation"]
    settings["enabled"] = variant != "baseline"
    settings["contact_search"] = variant in ("contact", "adaptive")
    settings["interrupt_recovery"] = variant in ("recovery", "adaptive")
    settings["recovery_in_mpc"] = variant in ("recovery", "adaptive")
    return out


def main(argv=None):
    """CLI: run the four variants on the same serve seeds and write per-variant evidence plus comparison.json /
    comparison.md. Returns the exit code.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO / "config" / "rally_adaptive.yaml")
    ap.add_argument("--rallies", type=evaluator.positive_int, default=20)
    ap.add_argument("--max-hits", type=evaluator.positive_int, default=30)
    ap.add_argument("--target-hits", type=evaluator.positive_int)
    ap.add_argument("--workers", type=evaluator.positive_int, default=2)
    ap.add_argument("--seed-start", type=evaluator.nonnegative_int, default=1000)
    ap.add_argument("--output-dir", type=Path, default=RESULTS / "controller_comparison")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-logs", action="store_true")
    ap.add_argument("--videos", action="store_true", help="also render baseline and combined-controller clips")
    ap.add_argument("--video-hits", type=evaluator.positive_int, default=6)
    args = ap.parse_args(argv)
    target = args.target_hits if args.target_hits is not None else args.max_hits
    if target > args.max_hits:
        ap.error("target-hits must be <= max-hits")
    cfg = load_config(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundles = {}
    code = 0
    for variant in VARIANTS:
        path = args.output_dir.resolve() / f"{variant}_config.yaml"
        path.write_text(yaml.safe_dump(variant_config(cfg, variant), sort_keys=False), encoding="utf-8")
        command = ["--config", str(path), "--rallies", str(args.rallies), "--max-hits", str(args.max_hits),
                   "--target-hits", str(target), "--workers", str(args.workers), "--seed-start", str(args.seed_start),
                   "--output-dir", str(args.output_dir.resolve() / variant), "--tag", variant]
        if args.resume:
            command.append("--resume")
        if args.save_logs:
            command.append("--save-logs")
        status = evaluator.main(command)
        code = max(code, status)
        result = args.output_dir / variant / f"{variant}_evaluation.json"
        bundles[variant] = json.loads(result.read_text(encoding="utf-8"))
        if args.videos and variant in ("baseline", "adaptive") and not bundles[variant]["summary"]["errors"]:
            evaluator.main(["--config", str(path), "--skip-stats", "--video-seed", str(args.seed_start),
                            "--video-hits", str(args.video_hits), "--video", str(args.output_dir / f"{variant}.mp4")])
    comparisons = {v: paired_comparison(bundles["baseline"]["runs"], bundles[v]["runs"], target)
                   for v in VARIANTS if v != "baseline"}
    write_json(args.output_dir / "comparison.json", dict(target_hits=target, paired=comparisons,
                                                         summaries={v: bundles[v]["summary"] for v in VARIANTS}))
    md = ["# Paired controller comparison", "", "All conditions use the same serve seeds and physical parameters. "
          "Only the selected controller mechanisms change. Counts are capped observations; no gain is assumed.", "",
          "| Variant | Reached target | Mean observed hits | Execution errors | Median solve [ms] |",
          "|---|---|---|---|---|"]
    for v in VARIANTS:
        s = bundles[v]["summary"]
        solve = s["solver_time_s"]["median"]
        md.append(f"| {v} | {s['reached_target']['count']}/{s['trials']} | {s['observed_hits']['mean']} | "
                  f"{s['errors']} | {None if solve is None else 1000 * solve} |")
    md += ["", "Paired outcomes (errors excluded from hit differences, reported separately):", ""]
    for v, result in comparisons.items():
        md.append(f"- {v}: {result['only_changed_reached']} serves rescued, "
                  f"{result['only_baseline_reached']} lost relative to baseline; "
                  f"{result['error_pairs']} execution-error pairs; mean capped-hit difference "
                  f"{result['mean_observed_hit_difference']}.")
    text = "\n".join(md) + "\n"
    (args.output_dir / "comparison.md").write_text(text, encoding="utf-8")
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

"""Headline comparison of the main setting (migration cost 0.5) on 100 test episodes (seeds 1000-1099)
instead of 20, to tighten the confidence intervals. Seeds 1020-1099 were never used before, for training,
selection or the LLM searches. Paired bootstrap CIs over episodes; RL scores are means over 10 training seeds.

    .venv/bin/python eval_100.py --out results/proposal/main_100episodes.json
"""
import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from mec.baselines import run_episode
from eval_baselines import make_policy
from proposal_tables import episode_returns, paired_ci
from rl_plus_oracle import episode as rl_oracle_episode
from train_td3 import make_env

ROOT = Path("runs/proposal/main")
ENV = {"c_mig": 0.5}
SEEDS = list(range(1000, 1100))
RL = ["hybrid_td3_g0.98", "hybrid_ppo_g0.98", "oraclesplit_td3_g0.98", "full_td3_g0.98", "hybrid_td3_g0.0"]
RULES = ["triage:late", "triage:edge", "proportional:edge", "uniform:edge", "oracle:late"]


def rule_episode(job):
    name, seed = job
    warnings.filterwarnings("ignore")
    return run_episode(make_env(ENV), make_policy(name), seed)["return"]


def rl_episodes(run_dir):
    warnings.filterwarnings("ignore")
    return episode_returns(run_dir, SEEDS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", default="results/proposal/main_100episodes.json")
    args = p.parse_args()
    scores = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name in RULES:
            scores[name] = list(pool.map(rule_episode, [(name, s) for s in SEEDS]))
            print(f"{name:28s} {np.mean(scores[name]):7.1f}", flush=True)
        for name in RL:
            dirs = [ROOT / f"{name}_s{k}" for k in range(10)]
            if not all((d / "history.json").exists() for d in dirs):
                print(f"{name}: not trained, skipped")
                continue
            scores[name] = np.mean(list(pool.map(rl_episodes, dirs)), 0).tolist()
            print(f"{name:28s} {np.mean(scores[name]):7.1f}", flush=True)
        jobs = [(str(ROOT / f"hybrid_td3_g0.98_s{k}"), ENV, s, 40, 48) for k in range(10) for s in SEEDS]
        per = np.array([r["return"] for r in pool.map(rl_oracle_episode, jobs)]).reshape(10, len(SEEDS))
        scores["hybrid_td3_g0.98 + oracle split"] = per.mean(0).tolist()
        print(f"{'hybrid_td3_g0.98 + oracle split':28s} {per.mean():7.1f}", flush=True)
    rng = np.random.default_rng(0)
    lines = ["| policy | return (100 episodes) | vs triage:late (95% CI) | vs oracle:late (95% CI) |", "|---|---|---|---|"]
    table = {}
    for name, v in scores.items():
        row = dict(mean=float(np.mean(v)))
        cells = []
        for ref in ("triage:late", "oracle:late"):
            m, lo, hi = paired_ci(v, scores[ref], rng)
            row[f"vs {ref}"] = dict(diff=float(m), ci=[float(lo), float(hi)])
            cells.append("-" if name == ref else f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        table[name] = row
        lines.append(f"| {name} | {np.mean(v):.1f} | " + " | ".join(cells) + " |")
    print("\n".join(lines))
    Path(args.out).write_text(json.dumps(dict(episodes=SEEDS, env=ENV, scores=scores, table=table), indent=1))
    Path(args.out).with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

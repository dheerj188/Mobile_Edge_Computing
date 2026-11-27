"""The extension's table: LLM-guided RL on the 2D grid (migration cost 0.5, threshold hybrid, per-group
observations), 10 training seeds per variant, against the best rule, the myopic oracle and the LLM policy.

Each saved policy is replayed on the 20 test episodes; a variant's score on an episode is the mean over its
seeds, and differences get a paired bootstrap CI over episodes (all policies see the same episodes).

    .venv/bin/python grid_tables.py          # after run_llm_rl_pipeline.sh with SEEDS 0-9
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from proposal_tables import episode_returns, paired_ci

R, OUT = Path("runs/llm_rl"), Path("results/llm_rl")
VARIANTS = {"plain": "TD3", "shaped": "TD3 + LLM shaping", "anchor_rule": "TD3 anchored to the best rule",
            "anchor_llm": "TD3 anchored to the LLM policy", "anchor_llm_shaped": "TD3 anchored to the LLM policy + shaping"}


def main():
    fixed = json.loads((R / "paired.json").read_text())  # deterministic policies, scored on the same 20 episodes
    grid_base = next(e for e in json.loads(Path("results/grid/sweep_c_mig.json").read_text())
                     if e["env"].get("c_mig") == 0.5)["table"]
    refs = {"best rule (triage:edge)": np.array(fixed["rule"]), "myopic oracle (oracle:edge)":
            np.array(grid_base["oracle:edge"]["returns"]), "LLM policy alone": np.array(fixed["llm_policy"])}
    assert abs(refs["best rule (triage:edge)"].mean() - grid_base["triage:edge"]["return"]) < 1e-6
    dirs = [R / f"{v}_s{s}" for v in VARIANTS for s in range(10)]
    with ProcessPoolExecutor(5) as pool:
        per_seed = dict(zip(dirs, pool.map(episode_returns, dirs)))
    rng, rows = np.random.default_rng(0), []
    lines = ["| policy | return | seeds: min - max | vs best rule (95% CI) | vs myopic oracle | vs LLM policy alone |",
             "|---|---|---|---|---|---|"]
    for name, ref in refs.items():
        lines.append(f"| {name} | {ref.mean():.1f} | - | | | |")
    for v, label in VARIANTS.items():
        seeds = np.array([per_seed[R / f"{v}_s{s}"] for s in range(10)])
        ep = seeds.mean(0)
        row = dict(variant=v, label=label, mean=float(ep.mean()), per_seed=seeds.mean(1).tolist(), episodes=ep.tolist())
        cells = []
        for name, ref in refs.items():
            m, lo, hi = paired_ci(ep, ref, rng)
            row[name] = dict(diff=float(m), ci=[float(lo), float(hi)])
            cells.append(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        rows.append(row)
        lines.append(f"| {label} | {ep.mean():.1f} | {seeds.mean(1).min():.1f} - {seeds.mean(1).max():.1f} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print(table)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "llm_rl_10seeds.json").write_text(json.dumps(dict(references={k: v.tolist() for k, v in refs.items()},
                                                             variants=rows), indent=1))
    (OUT / "llm_rl_10seeds.md").write_text(table + "\n")


if __name__ == "__main__":
    main()

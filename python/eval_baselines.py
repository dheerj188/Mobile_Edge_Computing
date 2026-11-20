"""Evaluate the heuristics and the per-slot oracles on the closed-loop environment.

    .venv/bin/python eval_baselines.py                          # default environment
    .venv/bin/python eval_baselines.py --sweep c_mig 0 0.2 0.5 1
    .venv/bin/python eval_baselines.py --policies triage:late oracle: oracle:late --env backhaul=0.2
    .venv/bin/python eval_baselines.py --grid --sweep route_aware 0 1      # the 2D street grid

A policy is `split:migration`, with split in uniform / proportional / triage / oracle and migration in
never / late / edge / all. `oracle:` (no migration rule) is the fully myopic per-slot oracle;
`oracle:late` lets the oracle choose the splits and migrates by rule. Every policy sees the same episodes.
"""
import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from mec.baselines import SlotOracle, heuristic, run_episode
from mec.closed_loop import Config
from mec.grid import GridConfig
from train_td3 import EVAL_SEEDS, make_env, parse_env

DEFAULT = ["uniform:edge", "proportional:never", "proportional:late", "proportional:edge", "proportional:all",
           "triage:never", "triage:late", "triage:edge", "triage:all", "oracle:", "oracle:late", "oracle:edge"]


def make_policy(name, **oracle_kw):
    split, _, migration = name.partition(":")
    return SlotOracle(migration or None, **oracle_kw) if split == "oracle" else heuristic(split, migration)


def _episode(job):
    name, seed, env_kw, oracle_kw, grid = job
    warnings.filterwarnings("ignore")  # CMA-ES warns about flat fitness: the reward is piecewise constant
    return run_episode(make_env(env_kw, grid), make_policy(name, **oracle_kw), seed)


def evaluate(names, env_kw, seeds, pool, oracle_kw={}, grid=False):
    """Mean of every metric per policy, with a 95% bootstrap interval on the return."""
    rng, table = np.random.default_rng(0), {}
    for name in names:
        eps = list(pool.map(_episode, [(name, s, env_kw, oracle_kw, grid) for s in seeds]))
        row = {k: float(np.mean([e[k] for e in eps])) for k in eps[0]}
        g = np.array([e["return"] for e in eps])
        lo, hi = np.percentile(rng.choice(g, (2000, len(g))).mean(1), [2.5, 97.5])
        table[name] = dict(row, ci=[float(lo), float(hi)], returns=g.tolist())
    return table


def show(table):
    print(f"  {'policy':20s} {'return':>8s} {'95% CI':>17s} {'utility':>8s} {'violate':>8s} {'migr/slot':>9s} {'remote':>7s} {'backlog':>8s}")
    for name, r in table.items():
        print(f"  {name:20s} {r['return']:8.1f}  [{r['ci'][0]:6.1f}, {r['ci'][1]:6.1f}] {r['utility'] / r['users']:8.2f} "
              f"{r['violations'] / r['users']:8.2f} {r['migrations']:9.2f} {r['remote']:7.1f} {r['backlog']:8.1f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policies", nargs="*", default=DEFAULT)
    p.add_argument("--env", nargs="*", default=[], metavar="NAME=VALUE")
    p.add_argument("--sweep", nargs="+", default=None, metavar=("NAME", "VALUE"), help="one Config field and its values")
    p.add_argument("--episodes", type=int, default=len(EVAL_SEEDS))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--oracle-iters", type=int, default=40, help="CMA-ES generations per slot")
    p.add_argument("--oracle-popsize", type=int, default=48)
    p.add_argument("--grid", action="store_true", help="use the 2D street grid instead of the corridor")
    p.add_argument("--out", default=None, help="json file for the results")
    args = p.parse_args()

    base = parse_env(args.env, args.grid)
    seeds = [EVAL_SEEDS[0] + i for i in range(args.episodes)]
    settings = [base] if not args.sweep else [dict(base, **parse_env([f"{args.sweep[0]}={v}"], args.grid))
                                              for v in args.sweep[1:]]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for env_kw in settings:
            print(("grid " if args.grid else "") + str(env_kw or "default environment"),
                  vars((GridConfig if args.grid else Config)(**env_kw)) if not env_kw else "")
            table = evaluate(args.policies, env_kw, seeds, pool, dict(iters=args.oracle_iters, popsize=args.oracle_popsize),
                             args.grid)
            show(table)
            results.append(dict(grid=args.grid, env=env_kw, table=table))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()

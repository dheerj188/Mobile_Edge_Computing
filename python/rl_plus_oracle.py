"""RL for the sequential decision, optimisation for the per-slot one: each slot, a trained hybrid TD3 policy
chooses the migrations and the per-slot oracle (CMA-ES on the true simulator, as in `oracle:late`) chooses the
BRB and CRB splits given those migrations. No retraining: the policies were trained with the triage split.

Compared, on the same test episodes, with `oracle:late` (same optimiser, rule-based migration) and with the
hybrid TD3 policy itself (triage split).

    .venv/bin/python rl_plus_oracle.py --settings main arrival6.5 --out results/proposal/rl_plus_oracle.json
"""
import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from mec.baselines import SlotOracle, run_episode
from mec.closed_loop import ClosedLoopEnv
from mec.td3 import TD3
from train_td3 import EVAL_SEEDS

ROOT = Path("runs/proposal")
SETTINGS = {"main": ("main", {}), "arrival6.5": ("sweep_arrival6.5", {"arrival_rate": 6.5}),
            "arrival3.5": ("sweep_arrival3.5", {"arrival_rate": 3.5}), "cmig0.2": ("sweep_cmig0.2", {"c_mig": 0.2}),
            "cmig1.0": ("sweep_cmig1.0", {"c_mig": 1.0}), "backhaul0.05": ("sweep_backhaul0.05", {"backhaul": 0.05}),
            "backhaul0.2": ("sweep_backhaul0.2", {"backhaul": 0.2})}


def rl_migration(run_dir):
    """The migration fractions a fraction-hybrid TD3 policy chooses in the environment's current state."""
    meta = json.loads((Path(run_dir) / "history.json").read_text())
    assert meta["hybrid"] == "fraction"
    env = ClosedLoopEnv(**meta["env"])
    agent = TD3(gamma=meta["gamma"], seed=0, n_obs=env.observation_space.shape[0], n_act=env.n_mig if hasattr(env, "n_mig")
                else env.action_space.shape[0] - env.n_split, n_split=0, **meta.get("agent", {}))
    agent.actor.load_state_dict(torch.load(Path(run_dir) / "actor.pt"))
    return lambda env: np.clip(agent.act(env._obs()), 0.0, 1.0)


def episode(job):
    run_dir, env_kw, seed, iters, popsize = job
    warnings.filterwarnings("ignore")  # CMA-ES warns about flat fitness: the reward is piecewise constant
    torch.set_num_threads(1)
    oracle = SlotOracle(None, iters=iters, popsize=popsize)
    oracle.migration = rl_migration(run_dir)  # the oracle now only chooses the splits
    return run_episode(ClosedLoopEnv(**env_kw), oracle, seed)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--settings", nargs="+", default=["main", "arrival6.5"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--episodes", type=int, default=len(EVAL_SEEDS))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--oracle-iters", type=int, default=40)
    p.add_argument("--oracle-popsize", type=int, default=48)
    p.add_argument("--out", default="results/proposal/rl_plus_oracle.json")
    args = p.parse_args()
    seeds = [EVAL_SEEDS[0] + i for i in range(args.episodes)]
    out = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.settings:
            if name in out:
                continue
            group, change = SETTINGS[name]
            env_kw = {"c_mig": 0.5, **change}
            jobs = [(str(ROOT / group / f"hybrid_td3_g0.98_s{s}"), env_kw, e, args.oracle_iters, args.oracle_popsize)
                    for s in range(args.seeds) for e in seeds]
            res = list(pool.map(episode, jobs))
            per = np.array([r["return"] for r in res]).reshape(args.seeds, len(seeds))
            out[name] = dict(env=env_kw, episodes=seeds, returns_per_seed=per.tolist(),
                             info={k: float(np.mean([r[k] for r in res])) for k in res[0] if k != "return"})
            Path(args.out).write_text(json.dumps(out, indent=1))
            print(f"{name}: RL migration + oracle split {per.mean():.1f} (seeds {per.mean(1).min():.1f} - {per.mean(1).max():.1f})",
                  flush=True)


if __name__ == "__main__":
    main()

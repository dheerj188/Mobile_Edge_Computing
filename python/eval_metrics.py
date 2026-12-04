"""Service-level metrics promised in the proposal: mean delay per service, violation rate and migrations per
slot, for the rules, the oracles and the trained RL policies, on the 20 test episodes (seeds 1000-1019).

A violation is a vehicle whose delay exceeds tau_max = 0.5 s, that received no resources, or whose instance is
down for the slot because it is being migrated. The violation rate is violations / vehicles over the episode.
A vehicle with no resources (or down) counts as 0.5 s in the mean delay, as in the capstone's metrics.
RL rows are means over the 10 training seeds; the discounted return is reported as a check against Table 3.

    .venv/bin/python eval_metrics.py --out results/proposal/service_metrics.json
"""
import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from eval_baselines import make_policy
from train_td3 import ALGOS, EVAL_GAMMA, EVAL_SEEDS, make_env

ROOT = Path("runs/proposal")
SETTINGS = {"main": ("main", {"c_mig": 0.5}), "load 6.5": ("sweep_arrival6.5", {"c_mig": 0.5, "arrival_rate": 6.5})}
RULES = ["uniform:edge", "proportional:edge", "triage:edge", "triage:late", "oracle", "oracle:late"]
RL = {"main": ["full_td3_g0.98", "hybrid_td3_g0.0", "hybrid_ppo_g0.98", "hybrid_td3_g0.98"],
      "load 6.5": ["hybrid_td3_g0.98"]}


def summarise(infos, rewards):
    """Episode metrics from the per-slot info dicts."""
    users = sum(i["users"] for i in infos)
    return dict(
        ret=float(sum(EVAL_GAMMA ** t * r for t, r in enumerate(rewards))),
        violation_rate=float(sum(i["violations"] for i in infos) / users),
        migrations=float(np.mean([i["migrations"] for i in infos])),
        **{f"delay_{k}": float(np.mean([i[f"delay_{k}"] for i in infos])) for k in (1, 2, 3)},
    )


def run(env, act, seed):
    obs, _ = env.reset(seed=seed)
    infos, rewards, done = [], [], False
    while not done:
        obs, r, done, _, info = env.step(act(obs))
        infos.append(info)
        rewards.append(r)
    return summarise(infos, rewards)


def rule_job(job):
    name, env_kw, seed = job
    warnings.filterwarnings("ignore")  # CMA-ES warns about flat fitness: the reward is piecewise constant
    env, policy = make_env(env_kw), make_policy(name)
    return run(env, lambda _obs: policy(env), seed)


def rl_job(run_dir):
    torch.set_num_threads(1)
    meta = json.loads((Path(run_dir) / "history.json").read_text())
    env = make_env(meta["env"], meta.get("grid", False), meta["hybrid"])
    agent = ALGOS[meta.get("algo", "td3")](gamma=meta["gamma"], seed=0, n_obs=env.observation_space.shape[0],
                                           n_act=env.action_space.shape[0], n_split=env.n_split, **meta.get("agent", {}))
    agent.actor.load_state_dict(torch.load(Path(run_dir) / "actor.pt"))
    return [run(env, agent.act, s) for s in EVAL_SEEDS]


def mean_rows(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", default="results/proposal/service_metrics.json")
    args = p.parse_args()
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for setting, (group, env_kw) in SETTINGS.items():
            table = {}
            for name in RULES:
                table[name] = mean_rows(list(pool.map(rule_job, [(name, env_kw, s) for s in EVAL_SEEDS])))
            for name in RL[setting]:
                per_seed = pool.map(rl_job, [str(ROOT / group / f"{name}_s{k}") for k in range(10)])
                table[name] = mean_rows([r for rows in per_seed for r in rows])
            out[setting] = table
            print(f"\n{setting}\n  {'policy':22s} {'return':>8s} {'viol.%':>7s} {'migr':>5s} "
                  f"{'d1 ms':>6s} {'d2 ms':>6s} {'d3 ms':>6s}")
            for name, r in table.items():
                print(f"  {name:22s} {r['ret']:8.1f} {100 * r['violation_rate']:7.1f} {r['migrations']:5.2f} "
                      + " ".join(f"{1000 * r[f'delay_{k}']:6.0f}" for k in (1, 2, 3)), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

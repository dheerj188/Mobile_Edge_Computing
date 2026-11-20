"""Train TD3 on the closed-loop environment and log the evaluation return.

    .venv/bin/python train_td3.py --gamma 0.98 --seed 0 --out runs/td3/g98_s0
    .venv/bin/python train_td3.py --gamma 0 --seed 0 --out runs/td3/g0_s0      # the myopic learner
    .venv/bin/python train_td3.py --grid --env route_aware=1 --out runs/td3/grid_g98_s0
    .venv/bin/python train_td3.py --hybrid --env c_mig=0.5 --out runs/td3/hyb_g98_s0  # RL migrates, a rule splits
    .venv/bin/python train_td3.py --hybrid threshold --grid --env group_obs=1 --out runs/td3/hyb_thr_s0

Environment settings are passed as name=value, e.g. `--env c_mig=0.5 backhaul=0.2`; tuples as
comma-separated values, e.g. `--grid --env exit_weights=0.7,0.1,0.1,0.1`. `--grid` uses the 2D grid.
Whatever gamma the agent is trained with, the evaluation return is discounted with 0.98.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mec.closed_loop import ClosedLoopEnv, Config
from mec.grid import GridConfig, GridEnv
from mec.hybrid import HybridEnv
from mec.td3 import TD3

EVAL_SEEDS = range(1000, 1020)  # held-out episodes, shared by every agent and baseline
EVAL_GAMMA = 0.98


def evaluate(agent, env, seeds=EVAL_SEEDS):
    """Mean discounted return of the greedy policy, and the mean of each info field per slot."""
    returns, log = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        g, t, done = 0.0, 0, False
        while not done:
            obs, r, done, _, info = env.step(agent.act(obs))
            g += EVAL_GAMMA ** t * r
            t += 1
            log.append(info)
        returns.append(g)
    return float(np.mean(returns)), {k: float(np.mean([i[k] for i in log])) for k in log[0]}


def make_env(env_kw, grid=False, hybrid=False):
    """hybrid: False, or how the agent's migration action is read ("fraction" / "threshold"; True = "fraction")."""
    env = GridEnv(**env_kw) if grid else ClosedLoopEnv(**env_kw)
    return HybridEnv(env, "fraction" if hybrid is True else hybrid) if hybrid else env


def train(gamma, seed, episodes, env_kw, out=None, eval_every=50, warmup=2000, quiet=False, grid=False, hybrid=False,
          **agent_kw):
    torch.set_num_threads(1)  # small networks: threads only add overhead
    env, eval_env = make_env(env_kw, grid, hybrid), make_env(env_kw, grid, hybrid)
    agent = TD3(gamma=gamma, seed=seed, n_obs=env.observation_space.shape[0], n_act=env.action_space.shape[0],
                n_split=env.n_split, **agent_kw)
    history, t0, steps = [], time.perf_counter(), 0
    for ep in range(episodes + 1):
        if ep % eval_every == 0:
            g, info = evaluate(agent, eval_env)
            history.append(dict(episode=ep, steps=steps, seconds=time.perf_counter() - t0, eval_return=g, **info))
            if not quiet:
                print(f"gamma={gamma} seed={seed} episode {ep:5d}  return {g:7.1f}  migrations/slot {info['migrations']:.2f}  "
                      f"remote {info['remote']:.1f}  backlog {info['backlog']:.1f}  [{history[-1]['seconds']:.0f}s]", flush=True)
        if ep == episodes:
            break
        obs, _ = env.reset(seed=seed * 100_000 + ep)  # training episodes never collide with EVAL_SEEDS < 100_000
        done = False
        while not done:
            action = agent.random_action() if steps < warmup else agent.act(obs, explore=True)
            next_obs, r, done, _, _ = env.step(action)
            agent.store(obs, action, r, done, next_obs)
            obs, steps = next_obs, steps + 1
            if steps >= warmup:
                agent.update()
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(agent.actor.state_dict(), out / "actor.pt")
        with open(out / "history.json", "w") as f:
            json.dump(dict(gamma=gamma, seed=seed, grid=grid, hybrid=hybrid, env=env_kw, agent=agent_kw, history=history),
                      f, indent=1)
    return history


def parse_env(pairs, grid=False):
    """['c_mig=0.5', 'exit_weights=0.7,0.1,0.1,0.1', 'route_aware=1'] -> typed Config / GridConfig values."""
    fields = (GridConfig if grid else Config).__dataclass_fields__
    out = {}
    for k, v in (p.split("=", 1) for p in pairs):
        if k not in fields:
            raise SystemExit(f"unknown environment setting {k!r}; choose from {', '.join(fields)}")
        kind = fields[k].type
        out[k] = (tuple(float(x) for x in v.split(",")) if kind is tuple else v.lower() in ("1", "true", "yes")
                  if kind is bool else v if kind is str else kind(v))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--out", default=None)
    p.add_argument("--env", nargs="*", default=[], metavar="NAME=VALUE")
    p.add_argument("--grid", action="store_true", help="use the 2D street grid instead of the corridor")
    p.add_argument("--hybrid", nargs="?", const="fraction", default=False, choices=["fraction", "threshold"],
                   help="the agent decides migrations only (as fractions or thresholds); the triage rule splits")
    args = p.parse_args()
    train(args.gamma, args.seed, args.episodes, parse_env(args.env, args.grid), args.out, grid=args.grid,
          hybrid=args.hybrid)


if __name__ == "__main__":
    main()

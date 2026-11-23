"""The capstone's per-user DQN migration baseline, ported to the closed-loop corridor.

As in the capstone (mec/env_dqn.py, mec/dqn.py): one Q network scores migrate / stay for each migration
candidate from 4 features, [vehicles under its RSU, vehicles under server A, CRBs free at the next server,
service id], with the capstone's network (100 tanh units, ReLU output), lr 0.01, buffer 2,000, batch 200, a
target network synced every 10 updates, and the per-user utility as reward. Resources are shared equally per
user, as in the capstone (BRBs per RSU and CRBs per server split by user count).

Approximation: the environment migrates the most overdue candidates of a service, so the DQN decides how many
of each service's candidates move; transitions are stored with what actually happened to each candidate (DQN
learns off-policy). Exploration: epsilon from 1 to 0.05 over the first two thirds of training.

    .venv/bin/python dqn_closed_loop.py --seed 0 --episodes 1500 --env c_mig=0.5 --out runs/main/dqn_s0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mec.baselines import _after_migration
from mec.buffer import ReplayBuffer
from mec.closed_loop import A, RSU_LEN, ClosedLoopEnv
from mec.dqn import Model
from mec.env import N_RSU, N_SERVICE
from mec.nets import mlp
from train_td3 import EVAL_GAMMA, EVAL_SEEDS, episode_seed, parse_env


def equal_split(env, mig):
    """BRBs of each RSU and CRBs of A shared equally per user, as in the capstone."""
    n_all, n_a = _after_migration(env, mig)
    return np.concatenate([n_all[:N_RSU].ravel(), n_a.sum(0)])


def features(env):
    """Capstone state of every migration candidate, grouped by service. Returns ([idx per service], states)."""
    p = env._prep()
    rsu = np.minimum((env.pos // RSU_LEN).astype(int), 2 * N_RSU - 1)
    per_rsu = np.bincount(rsu, minlength=2 * N_RSU)
    load_a = per_rsu[:N_RSU].sum()
    free_b = env.cfg.crb_b - env.bg
    states = [np.array([[per_rsu[rsu[i]], load_a, free_b, k + 1] for i in idx], dtype=np.float32).reshape(-1, 4)
              for k, idx in enumerate(p["cand"])]
    return p["cand"], rsu, states


def decide(model, states, explore):
    """Migrate / stay per candidate; returns the migration fraction per service and the chosen actions."""
    choices = []
    for s in states:
        if len(s) == 0:
            choices.append(np.zeros(0, dtype=bool))
        elif explore and model.training_mode:
            choices.append(np.array([model.choose_action(x) for x in s], dtype=bool))
        else:
            choices.append(model.greedy(s))
    frac = np.array([c.mean() if len(c) else 0.0 for c in choices])
    return frac, choices


def evaluate(model, env_kw, seeds=EVAL_SEEDS):
    model.training_mode = False
    env, returns, log = ClosedLoopEnv(**env_kw), [], []
    for seed in seeds:
        env.reset(seed=seed)
        g, t, done = 0.0, 0, False
        while not done:
            _, _, states = features(env)
            frac, _ = decide(model, states, explore=False)
            _, r, done, _, info = env.step(np.concatenate([equal_split(env, frac), frac]))
            g += EVAL_GAMMA ** t * r
            t += 1
            log.append(info)
        returns.append(g)
    model.training_mode = True
    return float(np.mean(returns)), {k: float(np.mean([i[k] for i in log])) for k in log[0]}


def train(seed, episodes, env_kw, out=None, eval_every=100, gamma=0.98, quiet=True):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(mlp(5, 100, 1, nn.ReLU()), 0.01, ReplayBuffer(2000, 4, 1), 200, update_freq=10, gamma=gamma,
                  eps=1.0, rng=rng)
    env = ClosedLoopEnv(**env_kw)
    history, t0 = [], time.perf_counter()
    for ep in range(episodes + 1):
        if ep % eval_every == 0:
            g, info = evaluate(model, env_kw)
            history.append(dict(episode=ep, seconds=time.perf_counter() - t0, eval_return=g, **info))
            if not quiet:
                print(f"dqn seed={seed} episode {ep}: {g:.1f}", flush=True)
        if ep == episodes:
            break
        model.eps = max(0.05, 1.0 - 0.95 * ep / (2 * episodes / 3))
        env.reset(seed=episode_seed(seed, ep))
        done = False
        while not done:
            cand, rsu, states = features(env)
            frac, _ = decide(model, states, explore=True)
            action = np.concatenate([equal_split(env, frac), frac])
            res = env._resolve(action)
            n_mig = res["n_mig"][0]
            util = res["utility"][0]  # (RSU, service, host)
            _, _, done, _, _ = env.step(action)
            # next-slot features of the same RSU and service (the capstone's next state)
            per_rsu_n = np.bincount(np.minimum((env.pos // RSU_LEN).astype(int), 2 * N_RSU - 1), minlength=2 * N_RSU)
            free_b_n = env.cfg.crb_b - env.bg
            for k in range(N_SERVICE):
                for j, i in enumerate(cand[k]):
                    moved = j < n_mig[k]  # the env moves the most overdue first
                    r = 0.0 if moved else float(util[rsu[i], k, A])
                    s_n = [per_rsu_n[rsu[i]], per_rsu_n[:N_RSU].sum(), free_b_n, k + 1]
                    model.memory.store_transition(states[k][j], [float(moved)], r, done, s_n)
                    model.step_cnt += 1
            if model.step_cnt > model.batch_size:
                model.learn()
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(model.Q.state_dict(), out / "q.pt")
        (out / "history.json").write_text(json.dumps(dict(algo="dqn_capstone", seed=seed, gamma=gamma, env=env_kw,
                                                          history=history), indent=1))
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--env", nargs="*", default=[], metavar="NAME=VALUE")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    train(args.seed, args.episodes, parse_env(args.env), args.out, args.eval_every, args.gamma, quiet=False)


if __name__ == "__main__":
    main()

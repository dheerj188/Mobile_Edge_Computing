"""DQN (per-user migration) training and evaluation loop (port of training_dqn.jl).

State for each user: [#Vehs under RSU, #Vehs under server 1, #Allocs made by server 2, User's service type]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mec import checkpoint
from mec.buffer import ReplayBuffer
from mec.data import load_series
from mec.dqn import Model
from mec.env_dqn import build_slot, reward
from mec.nets import mlp

N_STATE = 4
N_ACTION = 1


def greedy_policy(model):
    """Greedy choose_action, memoised: many users in a slot share the same state."""
    cache = {}

    def choose(s):
        key = tuple(s)
        if key not in cache:
            cache[key] = bool(model.greedy(s)[0])
        return cache[key]
    return choose


def evaluate(model, series):
    n_eps, n_t = len(series["allocs_2"]), len(series["allocs_2"][0])
    choose = greedy_policy(model)
    g_avg = 0.0
    for ep in range(n_eps):
        g_ep = 0.0
        for t in range(n_t):
            users, *_ = build_slot(series, ep, t, choose)
            g_ep += sum(reward(u) for u in users) * model.gamma ** t
        g_avg += g_ep / n_eps
    return g_avg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", default="noised_series_7_train.json")
    p.add_argument("--test", default="noised_series_7_test.json")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--out", default="runs/dqn")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)

    train, test = load_series(args.train), load_series(args.test)
    n_eps, n_t = len(train["allocs_2"]), len(train["allocs_2"][0])

    model = Model(
        mlp(N_STATE + N_ACTION, 100, 1, nn.ReLU()),
        0.01,
        ReplayBuffer(mem_size=2000, state_size=N_STATE, action_size=N_ACTION),
        200, update_freq=10, gamma=0.98, eps=0.99, rng=rng,
    )

    g_train, g_test, g_episodes = [], [], []
    for episode in range(1, args.episodes + 1):
        # Evaluate performance every 10 training rounds
        if episode % 10 == 0:
            model.training_mode = False
            g_train.append(evaluate(model, train))
            g_test.append(evaluate(model, test))
            print(f"Evaluation results for eval - round {episode / 10}.......\n"
                  f" Training  : {g_train[-1]}, Testing : {g_test[-1]}", flush=True)
            checkpoint.save(model.Q, out / "dqn_params" / f"{episode}.pt")
            model.training_mode = True
        g_ep = 0.0
        ep = episode % n_eps
        for t in range(n_t):
            users, states, next_states, terminated = build_slot(train, ep, t, model.choose_action)
            r_t = 0.0
            for user, s, s_n in zip(users, states, next_states):
                r = reward(user)
                model.memory.store_transition(s, [user.migrate_service], r, terminated, s_n)
                model.step_cnt += 1
                r_t += r
            g_ep += r_t * model.gamma ** t
            # If we have fewer samples than the batch size, do not train network
            if model.step_cnt > model.batch_size:
                model.learn()
        model.eps -= 1 / 2000
        g_episodes.append(g_ep)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "returns.json", "w") as f:
        json.dump({"train": g_train, "test": g_test, "episodes": g_episodes}, f)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot(g_train, label="train_data")
    plt.plot(g_test, label="test_data")
    plt.xlabel("Training round")
    plt.ylabel("Averaged Return")
    plt.legend()
    plt.savefig(out / "rewards.pdf")
    plt.figure()
    plt.plot(g_episodes)
    plt.xlabel("Training round")
    plt.ylabel("Return")
    plt.savefig(out / "rewards2.pdf")


if __name__ == "__main__":
    main()

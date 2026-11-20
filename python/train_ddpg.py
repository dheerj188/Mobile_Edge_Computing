"""DDPG training and evaluation loop (port of training.jl)."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mec import checkpoint
from mec.buffer import ReplayBuffer
from mec.data import load_series, normalize, raw_state
from mec.ddpg import Agent
from mec.env import N_ACTION, N_STATE, action_mapper, reward
from mec.nets import mlp


def evaluate(agent, series, n_eps, n_t):
    """Averaged discounted return over n_eps episodes."""
    total = 0.0
    for ep in range(n_eps):
        g_ep = 0.0
        for t in range(n_t):
            st = raw_state(series, ep, t)
            a = agent.choose_action(normalize(st))
            g_ep += reward(st, action_mapper(a)) * agent.gamma ** t
        total += g_ep
    return total / n_eps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", default="noised_series_7_train.json")
    p.add_argument("--test", default="noised_series_7_test.json")
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--out", default="runs/ddpg")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    torch.set_num_threads(1)  # tiny nets: threading overhead dominates
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)

    train, test = load_series(args.train), load_series(args.test)
    n_eps, n_t = len(train["allocs_2"]), len(train["allocs_2"][0])  # 50 episodes, 40 slots

    agent = Agent(
        mlp(N_STATE, 100, N_ACTION, nn.Sigmoid()),
        mlp(N_STATE + N_ACTION, 100, 1, nn.ReLU()),
        0.01, 0.01,
        ReplayBuffer(mem_size=2000, state_size=N_STATE, action_size=N_ACTION),
        120, gamma=0.98, tau=0.01, eps=1, rng=rng,
    )

    g_avg_train, g_avg_test = [], []  # Averaged returns for training / testing samples
    for episode in range(1, args.episodes + 1):
        # Evaluation occurs here
        if (episode - 1) % 10 == 0:
            print(f"*******episode {episode} starting*******")
            print(f"######Evaluation {episode // 10} started #########")
            agent.training_mode = False
            g_avg_train.append(evaluate(agent, train, n_eps, n_t))
            g_avg_test.append(evaluate(agent, test, n_eps, n_t))
            print(f"The averaged return for the train data is {g_avg_train[-1]}")
            print(f"The averaged return for the test data is {g_avg_test[-1]}", flush=True)
            # Checkpoint. Target networks are not saved: they only stabilise training.
            # To resume training, initialise the targets with the regular networks' params.
            checkpoint.save(agent.actor, out / "actor_params" / f"actor_{episode}.pt")
            checkpoint.save(agent.critic, out / "critic_params" / f"critic_{episode}.pt")
        # Evaluation ends here. Resume training
        agent.training_mode = True
        ep = episode % n_eps
        for t in range(n_t):  # Each episode is 40 slots long
            st = raw_state(train, ep, t)
            s = normalize(st)
            if t != n_t - 1:
                s_n, term = normalize(raw_state(train, ep, t + 1)), False
            else:
                s_n, term = s, True  # No s′ when episode terminates; store s as a placeholder.
            a = agent.choose_action(s)
            r = reward(st, action_mapper(a))
            agent.memory.store_transition(s, a, r, term, s_n)
            agent.step_cnt += 1
            # If we have fewer samples than the batch size, do not train network
            if agent.step_cnt > agent.batch_size:
                agent.learn()
        # agent.eps -= 0.001  # Uncomment for an epsilon-greedy approach

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "returns.json", "w") as f:
        json.dump({"train": g_avg_train, "test": g_avg_test}, f)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot(g_avg_train, label="train data")
    plt.plot(g_avg_test, label="test data")
    plt.xlabel("Episode")
    plt.ylabel("Averaged episodic reward")
    plt.legend()
    plt.savefig(out / "rewards.pdf")


if __name__ == "__main__":
    main()

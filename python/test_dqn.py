"""Evaluate a trained DQN migration policy on a test series (port of testing_dqn.jl)."""
import argparse

import torch
from torch import nn

from mec import checkpoint
from mec.data import load_series
from mec.dqn import Model
from mec.buffer import ReplayBuffer
from mec.env_dqn import build_slot
from mec.metrics import EpisodeMetrics, ensemble_average, report
from mec.nets import mlp
from train_dqn import N_ACTION, N_STATE, greedy_policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q", required=True, help="Q checkpoint (.pt, or .json exported from Julia)")
    p.add_argument("--test", default="noised_series_7_test.json")
    p.add_argument("--csv", default="veh_init.csv")
    args = p.parse_args()

    torch.set_num_threads(1)
    model = Model(mlp(N_STATE + N_ACTION, 100, 1, nn.ReLU()), 0.01,
                  ReplayBuffer(mem_size=1, state_size=N_STATE, action_size=N_ACTION), 200)
    checkpoint.load(model.Q, args.q)
    model.training_mode = False
    choose = greedy_policy(model)

    test = load_series(args.test)
    n_eps, n_t = len(test["allocs_2"]), len(test["allocs_2"][0])
    per_episode = []
    for ep in range(n_eps):
        m = EpisodeMetrics(n_t)
        for t in range(n_t):
            users, *_ = build_slot(test, ep, t, choose)
            m.record(t, users, sum(u.migrate_service for u in users))
        per_episode.append(m.means())
    report(ensemble_average(per_episode), args.csv)


if __name__ == "__main__":
    main()

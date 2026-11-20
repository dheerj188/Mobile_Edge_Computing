"""Evaluate a trained DDPG actor on a test series (port of testing.jl)."""
import argparse

import numpy as np
import torch
from torch import nn

from mec import checkpoint
from mec.data import load_series, normalize, raw_state
from mec.env import N_ACTION, N_STATE, action_mapper, snapshot
from mec.metrics import EpisodeMetrics, ensemble_average, report
from mec.nets import mlp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", required=True, help="actor checkpoint (.pt, or .json exported from Julia)")
    p.add_argument("--test", default="noised_series_7_test.json")
    p.add_argument("--csv", default="nw_init.csv")
    args = p.parse_args()

    torch.set_num_threads(1)
    # Only the actor is needed for evaluation.
    actor = mlp(N_STATE, 100, N_ACTION, nn.Sigmoid())
    checkpoint.load(actor, args.actor)
    actor.eval()

    test = load_series(args.test)
    n_eps, n_t = len(test["allocs_2"]), len(test["allocs_2"][0])
    per_episode = []
    for ep in range(n_eps):
        m = EpisodeMetrics(n_t, track_rsu=True)
        for t in range(n_t):
            st = raw_state(test, ep, t)
            with torch.no_grad():
                a = actor(torch.as_tensor(normalize(st))).numpy()
            users = snapshot(st, action_mapper(a))  # Obtain the snapshot of the users
            m.record(t, users, sum(u.mig_service for u in users))
        per_episode.append(m.means())

    info = ensemble_average(per_episode)
    info["possible_migs"] = np.mean([np.mean(test["rem_time_2"][ep]) for ep in range(n_eps)])
    report(info, args.csv)


if __name__ == "__main__":
    main()

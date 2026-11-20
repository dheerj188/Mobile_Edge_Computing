"""Evaluation metrics shared by test_ddpg.py and test_dqn.py (refer to the paper for definitions)."""
import csv
import json

import numpy as np

from .env import N_RSU, SERVICE_SET, service_delay


class EpisodeMetrics:
    """Per-slot metrics of one episode, mirroring the Delays/Counts/... arrays in testing.jl."""

    def __init__(self, n_t, track_rsu=False):
        n_s = len(SERVICE_SET)
        self.n_t = n_t
        self.delays = [[] for _ in range(n_s)]
        self.counts = np.zeros((n_s, n_t))
        self.allocs = np.zeros((n_s, n_t))
        self.non_allocs = np.zeros((n_s, n_t))
        self.violations = np.zeros((n_s, n_t))
        self.migrations = np.zeros(n_t)
        self.rsu_allocs = np.zeros((N_RSU, n_s, n_t)) if track_rsu else None

    def record(self, t, users, n_migs):
        """users need .service, .BRB, .CRB (and .rsu_id when tracking RSU allocations)."""
        self.migrations[t] = n_migs
        for app_indx, app in enumerate(SERVICE_SET):
            service_users = [u for u in users if u.service == app]
            n = len(service_users)
            # As in Julia: `> 1` and the first user's CRB.
            self.allocs[app_indx, t] = service_users[0].CRB * n if n > 1 else 0.0
            self.counts[app_indx, t] += n
            delays = []
            for u in service_users:
                if self.rsu_allocs is not None:
                    self.rsu_allocs[u.rsu_id - 1, app_indx, t] += u.BRB
                if u.BRB == 0 or u.CRB == 0:
                    d = app.max_thresh
                    self.non_allocs[app_indx, t] += 1
                    self.violations[app_indx, t] += 1
                else:
                    d = service_delay(app, u.BRB, u.CRB)
                    if d > app.max_thresh:
                        self.violations[app_indx, t] += 1
                delays.append(d)
            self.delays[app_indx].append(np.mean(delays) if delays else 0.0)

    def means(self):
        # NOTE: testing.jl push!es the per-slot delays onto zeros(40), so the mean runs over
        # 2*n_t entries (n_t of them zero). Kept identical so numbers match the Julia code.
        return dict(
            service_dels=np.array([np.mean(np.concatenate([np.zeros(self.n_t), d])) for d in self.delays]),
            vehicle_counts=self.counts.mean(1),
            allocs=self.allocs.mean(1),
            non_allocs=self.non_allocs.mean(1),
            violations=self.violations.mean(1),
            migs=self.migrations.mean(),
            **({"rsu_allocs": self.rsu_allocs.mean(2)} if self.rsu_allocs is not None else {}),
        )


def ensemble_average(episode_means):
    keys = episode_means[0].keys()
    return {k: np.mean([m[k] for m in episode_means], axis=0) for k in keys}


def report(info, csv_path):
    info = {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in info.items()}
    for key, val in info.items():
        print(f"{key} ----> {val}")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["first", "second"])
        for key, val in info.items():
            w.writerow([key, json.dumps(val)])

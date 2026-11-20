"""Add Latin-hypercube-sampled noise to a base series to make train/test episodes
(port of Code/time_series_gen/gen_series.py, without the unmaintained pyDOE dependency).

Usage: python gen_series.py base_series_7.json noised_series_7
writes noised_series_7_train.json and noised_series_7_test.json next to the base file.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from mec.data import DATA_DIR


def lhs(n, samples, rng):
    """Classic Latin hypercube, same algorithm as pyDOE.lhs(n, samples=samples)."""
    cut = np.linspace(0, 1, samples + 1)
    u = rng.random((samples, n))
    a, b = cut[:samples], cut[1:samples + 1]
    rdpoints = u * (b - a)[:, None] + a[:, None]
    H = np.zeros_like(rdpoints)
    for j in range(n):
        H[:, j] = rdpoints[rng.permutation(samples), j]
    return H


def noised(base_series, noise, n_eps, rng):
    out = {}
    for key, value in base_series.items():
        X0 = np.array(value)
        out[key] = []
        for episode in range(n_eps):
            X = np.floor(X0 + X0 * noise[:, episode])
            out[key].append([int(t) if t > 0 else 0 for t in X])
    # rem_time_2 = all vehicles under RSU 5 + a random part of those under RSU 4
    for episode in range(n_eps):
        x = sum(np.array(out[f"(5, {a})"][episode]) for a in range(1, 4))
        y = sum(np.array(out[f"(4, {a})"][episode]) for a in range(1, 4))
        w2 = np.array([rng.integers(t) if t > 0 else 0 for t in y])
        out["rem_time_2"][episode] = (x + w2).tolist()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base_file")
    p.add_argument("output_file")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--scale", type=float, default=0.12, help="std of the multiplicative Gaussian noise")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    base_path = Path(args.base_file)
    if not base_path.exists():
        base_path = DATA_DIR / base_path
    with open(base_path) as f:
        base_series = json.load(f)
    n_t = len(base_series["allocs_2"])

    for split in ("train", "test"):
        noise = norm(loc=0, scale=args.scale).ppf(lhs(args.episodes, n_t, rng))
        out = base_path.parent / f"{args.output_file}_{split}.json"
        with open(out, "w") as f:
            json.dump(noised(base_series, noise, args.episodes, rng), f)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()

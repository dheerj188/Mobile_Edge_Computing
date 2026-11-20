"""Draw the 2D grid at one slot: streets and their directions, zones, RSU cells and vehicles by host.

    .venv/bin/python plot_grid.py --seed 1000 --slot 10 --out runs/grid_snapshot.png
    .venv/bin/python plot_grid.py --policy triage:never --env exit_weights=0.7,0.1,0.1,0.1

Vehicles are coloured by the server that hosts their instance; a ring marks a vehicle served remotely,
a square one waiting at an intersection because its next block is full.
"""
import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eval_baselines import make_policy  # noqa: E402
from mec.grid import BLOCK, CELL, NEIGHBOURS, ORIGIN, ZONE_LEN, ZONE_NAMES, GridEnv, zone_of  # noqa: E402
from train_td3 import parse_env  # noqa: E402

COLOURS = ["#1f6feb", "#d97706", "#16a34a", "#9333ea", "#dc2626"]  # A N E S W


def draw(env, ax, title=""):
    st = env.st
    for z in range(5):
        ox, oy = ORIGIN[z]
        ax.add_patch(plt.Rectangle((ox, oy), ZONE_LEN, ZONE_LEN, fill=True, alpha=0.06, color=COLOURS[z], lw=0))
        ax.add_patch(plt.Rectangle((ox, oy), ZONE_LEN, ZONE_LEN, fill=False, lw=1.6, ec="#444"))
        for d in (CELL,):
            ax.plot([ox + d, ox + d], [oy, oy + ZONE_LEN], ls=":", lw=0.8, c="#888")
            ax.plot([ox, ox + ZONE_LEN], [oy + d, oy + d], ls=":", lw=0.8, c="#888")
        ax.text(ox + 0.15, oy + ZONE_LEN - 0.45, ZONE_NAMES[z] + (" (agent)" if z == 0 else ""), fontsize=10,
                weight="bold", color=COLOURS[z])
    for u, w in zip(st.edge_from, st.edge_to):
        (x0, y0), (x1, y1) = st.xy[u], st.xy[w]
        ax.plot([x0, x1], [y0, y1], c="#bbb", lw=1.2, zorder=1)
        ax.annotate("", xy=(x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0)), xytext=(x0 + 0.38 * (x1 - x0), y0 + 0.38 * (y1 - y0)),
                    arrowprops=dict(arrowstyle="-|>", color="#999", lw=0.8), zorder=1)
    for z in NEIGHBOURS:
        g = st.xy[st.gates[z]]
        ax.scatter(g[:, 0], g[:, 1], marker="x", c="#555", s=22, lw=1, zorder=2)
    x, y = env.positions()
    zone = zone_of(x, y)
    remote = env.host != zone
    waiting = env.s >= BLOCK
    for h in range(5):
        m = env.host == h
        ax.scatter(x[m & ~waiting], y[m & ~waiting], c=COLOURS[h], s=26, zorder=3, label=f"hosted on {ZONE_NAMES[h]}")
        ax.scatter(x[m & waiting], y[m & waiting], c=COLOURS[h], s=30, marker="s", zorder=3)
    ax.scatter(x[remote], y[remote], facecolors="none", edgecolors="k", s=70, lw=0.9, zorder=4, label="served remotely")
    ax.set_xlim(-5.3, 10.3)
    ax.set_ylim(-5.3, 10.3)
    ax.set_aspect("equal")
    ax.set_xlabel("km")
    ax.set_ylabel("km")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--slot", type=int, default=10, help="slots to play before drawing")
    p.add_argument("--policy", default="triage:edge")
    p.add_argument("--env", nargs="*", default=[], metavar="NAME=VALUE")
    p.add_argument("--out", default="runs/grid_snapshot.png")
    args = p.parse_args()
    warnings.filterwarnings("ignore")
    env, policy = GridEnv(**parse_env(args.env, grid=True)), make_policy(args.policy)
    env.reset(seed=args.seed)
    for _ in range(args.slot):
        env.step(policy(env))
    fig, ax = plt.subplots(figsize=(8, 8))
    draw(env, ax, f"slot {args.slot}, seed {args.seed}, policy {args.policy}: {len(env.s)} vehicles, "
                  f"{int((env.s >= BLOCK).sum())} waiting")
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

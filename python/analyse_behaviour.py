"""Why does hybrid TD3 beat the best rule (triage:late)? Replay both on the 20 test episodes and compare
what they do: when they migrate (slots to the edge of each migrated instance), and where the reward goes
(utility, migration cost, backlog cost), per slot.

Both policies use the same triage split, so every difference comes from the migration decisions.

    .venv/bin/python analyse_behaviour.py --out results/proposal/behaviour.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from mec.baselines import migration_rule
from train_td3 import ALGOS, EVAL_SEEDS, make_env

ROOT = Path("runs/proposal")


def replay(job):
    """Per-slot log of one policy: a run directory, or the name of a migration rule."""
    source, env_kw = job
    torch.set_num_threads(1)
    env = make_env(env_kw, False, "fraction")
    if source.startswith("rule:"):
        rule = migration_rule(source[5:])
        act = lambda obs: rule(env.unwrapped)  # noqa: E731
    else:
        meta = json.loads((Path(source) / "history.json").read_text())
        agent = ALGOS[meta["algo"]](gamma=meta["gamma"], seed=0, n_obs=env.observation_space.shape[0],
                                    n_act=env.action_space.shape[0], n_split=0, **meta["agent"])
        agent.actor.load_state_dict(torch.load(Path(source) / "actor.pt"))
        act = agent.act
    cfg, log = env.unwrapped.cfg, []
    for seed in EVAL_SEEDS:
        obs, _ = env.reset(seed=seed)
        done, t = False, 0
        while not done:
            a = act(obs)
            base = env.unwrapped
            p = base._prep()
            frac = env.fractions(a)
            res = base._resolve(env.full_action(a))
            n_mig = res["n_mig"][0]
            tte = [float(x) for k in range(len(n_mig)) for x in p["tte"][p["cand"][k][:n_mig[k]]]]
            n_cand = int(sum(len(c) for c in p["cand"]))
            free_b = float(cfg.crb_b - base.bg)  # CRBs of server B left by its background load
            tte_by_service = [[float(x) for x in p["tte"][p["cand"][k][:n_mig[k]]]] for k in range(len(n_mig))]
            load_a = int((base.host == 0).sum())  # instances on A before migrating
            obs, r, done, _, info = env.step(a)
            utility = float((res["n"] * res["utility"]).sum())
            log.append(dict(info, episode=seed, t=t, reward=float(r), utility_total=utility, mig_cost=cfg.c_mig * float(n_mig.sum()),
                            backlog_cost=cfg.c_backlog * float(res["backlog"].sum()), migrated_tte=tte,
                            candidates=n_cand, free_b=free_b, tte_by_service=tte_by_service, load_a=load_a, frac=[float(f) for f in frac]))
            t += 1
    return log


def summarise(logs):
    """Mean per slot over all slots of all logs (one log per seed)."""
    rows = [r for log in logs for r in log]
    out = {k: float(np.mean([r[k] for r in rows])) for k in ("reward", "utility_total", "mig_cost", "backlog_cost",
                                                             "migrations", "remote", "backlog", "violations",
                                                             "delay_1", "delay_2", "delay_3", "candidates")}
    tte = np.array([x for r in rows for x in r["migrated_tte"]])
    out["migrated_tte_hist"] = {f"{lo:g}..{hi:g}": float(((tte >= lo) & (tte < hi)).mean()) for lo, hi in
                                ((-np.inf, -1), (-1, 0), (0, 1), (1, 2), (2, np.inf))}
    out["migrated_tte_mean"] = float(tte.mean()) if len(tte) else float("nan")
    out["slots"] = len(rows)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="main")
    p.add_argument("--env", default='{"c_mig": 0.5}')
    p.add_argument("--out", default="results/proposal/behaviour.json")
    args = p.parse_args()
    env_kw = json.loads(args.env)
    sources = {"hybrid_td3_g0.98": [str(ROOT / args.group / f"hybrid_td3_g0.98_s{s}") for s in range(10)],
               "triage:late": ["rule:late"], "triage:edge": ["rule:edge"]}
    jobs = [(src, env_kw) for srcs in sources.values() for src in srcs]
    with ProcessPoolExecutor(3) as pool:
        logs = dict(zip([src for src, _ in jobs], pool.map(replay, jobs)))
    result = {name: summarise([logs[s] for s in srcs]) for name, srcs in sources.items()}
    for name, r in result.items():
        print(f"{name:18s} reward/slot {r['reward']:6.2f} = utility {r['utility_total']:6.2f} - migration {r['mig_cost']:5.2f}"
              f" - backlog {r['backlog_cost']:5.2f} | migrations {r['migrations']:.2f} of {r['candidates']:.1f} candidates,"
              f" remote {r['remote']:.2f}, backlog {r['backlog']:.1f}, violations {r['violations']:.1f}")
        print(f"{'':18s} slots to edge at migration: mean {r['migrated_tte_mean']:.2f}  "
              + "  ".join(f"[{k}) {v:.0%}" for k, v in r["migrated_tte_hist"].items()))
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

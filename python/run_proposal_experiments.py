"""All RL runs the proposal commits to, on the closed-loop corridor, with 10 seeds each. Resumable.

    nohup caffeinate -is .venv/bin/python run_proposal_experiments.py > runs/proposal/runner.log 2>&1 &

main:   migration cost 0.5 (the main setting), 1,500 episodes, seeds 0-9 (clean training seeds):
        full control (21 actions): capstone DDPG, DDPG with the three fixes, TD3, SAC, PPO (Dirichlet heads),
        each at gamma 0.98 and gamma 0; hybrid control (RL migrates, the triage rule splits): TD3, SAC, PPO
        at both discounts; and the capstone per-user DQN.
sweeps: TD3 hybrid at gamma 0.98 and 0, one setting changed at a time from the main setting:
        migration cost 0.2 / 1.0, arrival rate 3.5 / 6.5, backhaul 0.05 / 0.2 s.
residual: TD3 at gamma 0.98 with residual control (mec/hybrid.ResidualEnv) in the main setting and every sweep.
Each run writes runs/proposal/<group>/<name>_s<seed>/{history.json, actor.pt}.
"""
import argparse
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("runs/proposal")
MAIN_ENV = {"c_mig": 0.5}
SEEDS = range(10)
EPISODES = 1500
FINETUNE_GROUPS = ("main", "sweep_arrival6.5")
SWEEPS = (("cmig0.2", {"c_mig": 0.2}), ("cmig1.0", {"c_mig": 1.0}), ("arrival3.5", {"arrival_rate": 3.5}),
          ("arrival6.5", {"arrival_rate": 6.5}), ("backhaul0.05", {"backhaul": 0.05}), ("backhaul0.2", {"backhaul": 0.2}))


def jobs():
    out = []
    for s in SEEDS:
        for algo in ("ddpg_capstone", "ddpg", "td3", "sac", "ppo"):
            for g in (0.98, 0.0):
                out.append(("main", f"full_{algo}_g{g}", dict(algo=algo, gamma=g, hybrid=False, env=MAIN_ENV), s))
        for algo in ("td3", "sac", "ppo"):
            for g in (0.98, 0.0):
                out.append(("main", f"hybrid_{algo}_g{g}", dict(algo=algo, gamma=g, hybrid="fraction", env=MAIN_ENV), s))
        out.append(("main", "dqn_capstone_g0.98", dict(algo="dqn_capstone", gamma=0.98, env=MAIN_ENV), s))
    for name, change in SWEEPS:
        for s in SEEDS:
            for g in (0.98, 0.0):
                out.append((f"sweep_{name}", f"hybrid_td3_g{g}",
                            dict(algo="td3", gamma=g, hybrid="fraction", env={**MAIN_ENV, **change}), s))
    # added after the first 290 runs: residual control (corrections to the triage split + migrations), every setting
    for group, change in (("main", {}), *((f"sweep_{n}", c) for n, c in SWEEPS)):
        for s in SEEDS:
            out.append((group, "residual_td3_g0.98", dict(algo="td3", gamma=0.98, hybrid="residual",
                                                          env={**MAIN_ENV, **change}), s))
    # fine-tuning: residual control started from the trained hybrid TD3 of the same seed and setting (the
    # critic learns alone for the first 400 episodes = 16,000 updates); FINETUNE_GROUPS lists where it is run
    for group in FINETUNE_GROUPS:
        for s in SEEDS:
            out.append((group, "finetune_td3_g0.98", dict(algo="td3", gamma=0.98, hybrid="residual",
                                                         env={**MAIN_ENV, **dict(SWEEPS).get(group[6:], {})},
                                                         init_actor=str(ROOT / group / f"hybrid_td3_g0.98_s{s}" / "actor.pt"),
                                                         freeze_actor=16_000), s))
        for alpha in (2.5, 0.25):  # the same, kept near the starting policy (TD3+BC alpha; smaller = closer)
            for s in SEEDS:
                out.append((group, f"finetune_anchored{alpha}_td3_g0.98",
                            dict(algo="td3", gamma=0.98, hybrid="residual", env={**MAIN_ENV, **dict(SWEEPS).get(group[6:], {})},
                                 init_actor=str(ROOT / group / f"hybrid_td3_g0.98_s{s}" / "actor.pt"),
                                 freeze_actor=16_000, anchor="init", anchor_weight=alpha), s))
    # RL migration with the per-slot oracle's split, trained that way (slow: about 40 ms per slot)
    for group in FINETUNE_GROUPS:
        for s in SEEDS:
            out.append((group, "oraclesplit_td3_g0.98", dict(algo="td3", gamma=0.98, hybrid="oracle",
                                                            env={**MAIN_ENV, **dict(SWEEPS).get(group[6:], {})}), s))
    return out


def run(job):
    group, name, cfg, seed = job
    out = ROOT / group / f"{name}_s{seed}"
    if (out / "history.json").exists():
        return out, "skipped", 0.0
    warnings.filterwarnings("ignore")
    t0 = time.time()
    try:
        if cfg["algo"] == "dqn_capstone":
            from dqn_closed_loop import train as train_dqn
            train_dqn(seed, EPISODES, cfg["env"], out, eval_every=100, gamma=cfg["gamma"])
        else:
            from train_td3 import train
            extra = {k: cfg[k] for k in ("init_actor", "freeze_actor", "anchor", "anchor_weight") if k in cfg}
            train(cfg["gamma"], seed, EPISODES, cfg["env"], out, eval_every=100, quiet=True, hybrid=cfg["hybrid"],
                  algo=cfg["algo"], **extra)
        return out, "done", time.time() - t0
    except Exception:  # noqa: BLE001 - record and keep the other runs going
        (out.parent / f"{out.name}.error.txt").write_text(traceback.format_exc())
        return out, "FAILED", time.time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--only", default=None, help="run only groups whose name starts with this")
    args = p.parse_args()
    todo = [j for j in jobs() if args.only is None or j[0].startswith(args.only)]
    print(f"{len(todo)} runs", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(run, j) for j in todo]):
            out, status, secs = fut.result()
            n += 1
            print(f"[{n}/{len(todo)}  {(time.time() - t0) / 60:.0f} min] {status:7s} {out}  ({secs / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()

"""Generalisation test of the proposal: score the policies trained in the main setting (migration cost 0.5,
arrival rate 5, backhaul 0.1 s) on the test episodes of every sweep setting, without retraining, and compare
with the policies trained in that setting.

    .venv/bin/python generalise.py --out results/proposal/generalisation.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from mec.td3 import TD3
from train_td3 import evaluate, make_env

ROOT = Path("runs/proposal")
MAIN_ENV = {"c_mig": 0.5}
SETTINGS = {"main": {}, "cmig0.2": {"c_mig": 0.2}, "cmig1.0": {"c_mig": 1.0}, "arrival3.5": {"arrival_rate": 3.5},
            "arrival6.5": {"arrival_rate": 6.5}, "backhaul0.05": {"backhaul": 0.05}, "backhaul0.2": {"backhaul": 0.2}}


def score(job):
    run_dir, env_kw = job
    torch.set_num_threads(1)
    meta = json.loads((Path(run_dir) / "history.json").read_text())
    env = make_env(env_kw, False, meta["hybrid"])
    agent = TD3(gamma=meta["gamma"], seed=0, n_obs=env.observation_space.shape[0], n_act=env.action_space.shape[0],
                n_split=env.n_split, **meta["agent"])
    agent.actor.load_state_dict(torch.load(Path(run_dir) / "actor.pt"))
    g, info = evaluate(agent, env)
    return dict(return_=g, **info)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gamma", default="0.98")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", default="results/proposal/generalisation.json")
    args = p.parse_args()
    name = f"hybrid_td3_g{args.gamma}"
    jobs = [(ROOT / "main" / f"{name}_s{s}", {**MAIN_ENV, **change}) for change in SETTINGS.values()
            for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        scores = list(pool.map(score, jobs))
    result = {}
    for i, (setting, change) in enumerate(SETTINGS.items()):
        transfer = scores[i * args.seeds:(i + 1) * args.seeds]
        group = "main" if setting == "main" else f"sweep_{setting}"
        native = [json.loads((ROOT / group / f"{name}_s{s}" / "history.json").read_text())["history"][-1]
                  for s in range(args.seeds)]
        result[setting] = dict(env={**MAIN_ENV, **change},
                               transfer=[r["return_"] for r in transfer], native=[r["eval_return"] for r in native],
                               transfer_info={k: float(np.mean([r[k] for r in transfer])) for k in transfer[0] if k != "return_"})
        t, n = np.array(result[setting]["transfer"]), np.array(result[setting]["native"])
        print(f"{setting:13s} trained in main {t.mean():7.1f}   trained in setting {n.mean():7.1f}   "
              f"difference {t.mean() - n.mean():+6.1f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(policy=name, settings=result), indent=1))


if __name__ == "__main__":
    main()

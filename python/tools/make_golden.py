"""Record the golden numbers that tests/test_golden.py checks. Run it only to deliberately accept new numbers:

    .venv/bin/python tools/make_golden.py        # writes tests/fixtures/golden.json

Everything the report relies on is covered: the grid's dynamics, the best rules on the 20 test episodes in all
four settings (these are the baselines every table compares against), both hybrid action formats, the
evaluator of written policies, and short TD3 training runs (which lock the learning code too).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from mec.baselines import heuristic, run_episode  # noqa: E402
from mec.grid import GridEnv  # noqa: E402
from mec.llm_policy import RULE_CODE, run_episode as run_written  # noqa: E402
from train_td3 import EVAL_SEEDS, make_env, train  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "golden.json"
BEST_RULE = {"corridor": "w0.5", "grid": "w1"}


def grid_trajectory():
    env, rng = GridEnv(), np.random.default_rng(0)
    obs, _ = env.reset(seed=7)
    traj = dict(obs=[obs.tolist()], reward=[], info=[])
    done = False
    while not done:
        obs, r, done, _, info = env.step(rng.random(27))
        traj["obs"].append(obs.tolist())
        traj["reward"].append(r)
        traj["info"].append(info)
    return traj


def rule_tables():
    out = {}
    for where in ("corridor", "grid"):
        for cm in (0.2, 0.5):
            env = make_env({"c_mig": cm}, where == "grid")
            out[f"{where}_cm{cm}"] = [run_episode(env, heuristic("triage", BEST_RULE[where]), s)["return"] for s in EVAL_SEEDS]
    return out


def hybrid_returns():
    out = {}
    for where in ("corridor", "grid"):
        for mode in ("fraction", "threshold"):
            kw = {"c_mig": 0.5, **({"group_obs": True} if where == "grid" and mode == "threshold" else {})}
            env = make_env(kw, where == "grid", mode)
            n = env.action_space.shape[0]
            rets = []
            for s in (1000, 1001):
                env.reset(seed=s)
                g, t, done = 0.0, 0, False
                while not done:
                    _, r, done, _, _ = env.step(np.full(n, 0.6))
                    g += 0.98 ** t * r
                    t += 1
                rets.append(g)
            out[f"{where}_{mode}"] = rets
    return out


def written_policy():
    return {f"{'grid' if g else 'corridor'}_{obj}": run_written(RULE_CODE, 1000, {"c_mig": 0.5}, g, obj)[0]
            for g in (False, True) for obj in ("return", "myopic")}


def td3_traces():
    out = {}
    for where, hybrid in (("corridor", False), ("corridor", "threshold"), ("grid", "threshold")):
        kw = {"c_mig": 0.5, **({"group_obs": True} if where == "grid" else {})}
        hist = train(0.98, 0, 12, kw, eval_every=6, warmup=200, quiet=True, grid=where == "grid", hybrid=hybrid,
                     hidden=32, batch=32, legacy_seeds=True)
        out[f"{where}_{hybrid or 'full'}"] = [h["eval_return"] for h in hist]
    return out


PHI = "def potential(s):\n    return -2.0 * sum(s['backlog']) - 0.5 * sum(g['across'] for g in s['groups'])\n"


def td3_llm_traces():
    """Clean training seeds, potential-based shaping, and anchoring to a written policy (grid, threshold hybrid)."""
    kw = {"c_mig": 0.5, "group_obs": True}
    common = dict(eval_every=6, warmup=200, quiet=True, grid=True, hybrid="threshold", hidden=32, batch=32)
    runs = dict(plain={}, shaping=dict(shaping=PHI), anchor=dict(anchor=RULE_CODE, bc_steps=50),
                both=dict(shaping=PHI, anchor=RULE_CODE, bc_steps=50))
    return {k: [h["eval_return"] for h in train(0.98, 0, 12, kw, **common, **v)] for k, v in runs.items()}


if __name__ == "__main__":
    golden = dict(grid_trajectory=grid_trajectory(), rule_tables=rule_tables(), hybrid=hybrid_returns(),
                  written=written_policy(), td3=td3_traces(), td3_llm=td3_llm_traces())
    OUT.write_text(json.dumps(golden))
    print(f"wrote {OUT}")
    for k, v in golden["rule_tables"].items():
        print(f"  {k}: mean {np.mean(v):.1f}")
    print("  td3:", {k: [round(x, 2) for x in v] for k, v in golden["td3"].items()})

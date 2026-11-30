"""Tables of the proposal's experiments: RL against the rules and the myopic oracle in every setting.

For each setting, every saved policy is replayed on the 20 test episodes to get its per-episode returns; the
policy's score on an episode is the mean over its 10 training seeds. RL and baselines see the same episodes
(common random numbers), so differences get a paired bootstrap CI over episodes.

    .venv/bin/python proposal_tables.py          # after run_proposal_experiments.py and run_proposal_baselines.sh
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from train_td3 import ALGOS, EVAL_GAMMA, EVAL_SEEDS, make_env

ROOT, OUT = Path("runs/proposal"), Path("results/proposal")
SETTINGS = {  # name: (run group, baseline file, index in that file)
    "main (c_mig 0.5)": ("main", "baselines_main.json", 0),
    "c_mig 0.2": ("sweep_cmig0.2", "baselines_cmig.json", 0),
    "c_mig 1.0": ("sweep_cmig1.0", "baselines_cmig.json", 1),
    "arrival 3.5": ("sweep_arrival3.5", "baselines_arrival.json", 0),
    "arrival 6.5": ("sweep_arrival6.5", "baselines_arrival.json", 1),
    "backhaul 0.05": ("sweep_backhaul0.05", "baselines_backhaul.json", 0),
    "backhaul 0.2": ("sweep_backhaul0.2", "baselines_backhaul.json", 1),
}
MAIN_POLICIES = ["residual_td3_g0.98", "hybrid_td3_g0.98", "hybrid_ppo_g0.98", "full_td3_g0.98", "hybrid_td3_g0.0"]
SWEEP_POLICIES = ["residual_td3_g0.98", "hybrid_td3_g0.98"]
FINETUNE = ["oraclesplit_td3_g0.98", "finetune_td3_g0.98", "finetune_anchored2.5_td3_g0.98", "finetune_anchored0.25_td3_g0.98"]  # main, arrival 6.5 only (oraclesplit = trained with the per-slot oracle split)


def episode_returns(run_dir, seeds=EVAL_SEEDS):
    torch.set_num_threads(1)
    meta = json.loads((Path(run_dir) / "history.json").read_text())
    env = make_env(meta["env"], meta.get("grid", False), meta["hybrid"])
    agent = ALGOS[meta.get("algo", "td3")](gamma=meta["gamma"], seed=0, n_obs=env.observation_space.shape[0],
                                n_act=env.action_space.shape[0], n_split=env.n_split, **meta.get("agent", {}))
    agent.actor.load_state_dict(torch.load(Path(run_dir) / "actor.pt"))
    out = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        g, t, done = 0.0, 0, False
        while not done:
            obs, r, done, _, _ = env.step(agent.act(obs))
            g += EVAL_GAMMA ** t * r
            t += 1
        out.append(g)
    return out


def paired_ci(a, b, rng, n=10000):
    d = np.asarray(a) - np.asarray(b)
    return d.mean(), *np.percentile(d[rng.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def main():
    jobs = [(s, p) for s, (g, _, _) in SETTINGS.items() for p in (MAIN_POLICIES if g == "main" else SWEEP_POLICIES) + FINETUNE
            if (ROOT / g / f"{p}_s0" / "history.json").exists()]
    dirs = [[ROOT / SETTINGS[s][0] / f"{p}_s{k}" for k in range(10)] for s, p in jobs]
    with ProcessPoolExecutor(5) as pool:
        per_seed = list(pool.map(episode_returns, [d for ds in dirs for d in ds]))
    rng, rows, lines = np.random.default_rng(0), [], []
    for i, (setting, policy) in enumerate(jobs):
        rl = np.mean(per_seed[i * 10:(i + 1) * 10], 0)  # per episode, mean over seeds
        group, bfile, idx = SETTINGS[setting]
        base = json.loads((OUT / bfile).read_text())[idx]["table"]
        best_rule = max((k for k in base if not k.startswith("oracle")), key=lambda k: base[k]["return"])
        row = dict(setting=setting, policy=policy, rl=float(rl.mean()), rl_episodes=rl.tolist(), best_rule=best_rule,
                   baselines={k: v["return"] for k, v in base.items()})
        for ref in (best_rule, "oracle:late"):
            m, lo, hi = paired_ci(rl, base[ref]["returns"], rng)
            row[f"vs {ref}"] = dict(diff=float(m), ci=[float(lo), float(hi)])
        rows.append(row)
        r, o = row[f"vs {best_rule}"], row["vs oracle:late"]
        lines.append(f"| {setting} | {policy} | {rl.mean():.1f} | {best_rule} {base[best_rule]['return']:.1f} | "
                     f"{r['diff']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] | {base['oracle:late']['return']:.1f} | "
                     f"{o['diff']:+.1f} [{o['ci'][0]:+.1f}, {o['ci'][1]:+.1f}] |")
    table = "\n".join(["| setting | policy | RL | best rule | RL - rule (95% CI) | myopic oracle (late) | RL - oracle (95% CI) |",
                       "|---|---|---|---|---|---|---|", *lines])
    print(table)
    (OUT / "rl_vs_baselines.json").write_text(json.dumps(rows, indent=1))
    (OUT / "rl_vs_baselines.md").write_text(table + "\n")


if __name__ == "__main__":
    main()

"""Part 1 of the proposal: diagnose the capstone's open-loop benchmark.

On the open-loop benchmark (noised_series_7, 50 train and 50 test episodes) the state is replayed from a file,
so the action never affects the next state: the MDP is a contextual bandit and gamma = 0 loses nothing. This
script measures
  1. the two heuristics (uniform and proportional splits, migrate 50%);
  2. the capstone DDPG at gamma = 0.98 and at gamma = 0;
  3. the three fixes, one at a time and together: a linear critic output (no ReLU), softmax action heads
     (instead of sigmoid outputs normalised afterwards), and standardised inputs (instead of L2 normalisation);
  4. how often the original critic starts dead (ReLU output 0 on every state), over many initialisations.
Every policy is scored on the test episodes with discount 0.98. The headline is the FINAL score (mean of the
last 5 evaluations), so nothing is selected on the test episodes; the best evaluation is reported too, because
the proposal quotes it.

    .venv/bin/python diagnose_open_loop.py --out results/diagnosis      # about 10 minutes
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mec.buffer import ReplayBuffer
from mec.data import load_series, normalize, raw_state
from mec.ddpg import Agent
from mec.env import N_ACTION, N_RSU, N_SERVICE, N_STATE, SERVICE_SET, action_mapper, reward
from mec.nets import mlp

EVAL_GAMMA = 0.98
TRAIN, TEST = "noised_series_7_train.json", "noised_series_7_test.json"
N_SPLIT = (N_RSU + 1) * N_SERVICE  # 18 split outputs; the last output is the migration fraction

VARIANTS = {  # name: (critic output, action heads, inputs)
    "original": ("relu", "sigmoid", "l2"),
    "fix_critic": ("linear", "sigmoid", "l2"),
    "fix_heads": ("relu", "softmax", "l2"),
    "fix_inputs": ("relu", "sigmoid", "standard"),
    "all_fixes": ("linear", "softmax", "standard"),
    "critic_inputs": ("linear", "sigmoid", "standard"),  # the two fixes that do not hurt
}
RUNS = [("original", 0.98), ("original", 0.0), ("fix_critic", 0.98), ("fix_heads", 0.98), ("fix_inputs", 0.98),
        ("all_fixes", 0.98), ("all_fixes", 0.0), ("fix_inputs", 0.0), ("critic_inputs", 0.98), ("critic_inputs", 0.0)]


class SoftmaxHeads(nn.Module):
    """Same body as the capstone actor; one softmax per split and a sigmoid for the migration fraction."""

    def __init__(self):
        super().__init__()
        self.net = mlp(N_STATE, 100, N_ACTION, nn.Identity())

    def forward(self, x):
        z = self.net(x)
        lead = z.shape[:-1]
        split = torch.softmax(z[..., :N_SPLIT].reshape(*lead, -1, N_SERVICE), -1).reshape(*lead, N_SPLIT)
        return torch.cat([split, torch.sigmoid(z[..., N_SPLIT:])], -1)


def build(variant, gamma, rng):
    critic_out, heads, _ = VARIANTS[variant]
    actor = mlp(N_STATE, 100, N_ACTION, nn.Sigmoid()) if heads == "sigmoid" else SoftmaxHeads()
    critic = mlp(N_STATE + N_ACTION, 100, 1, nn.ReLU() if critic_out == "relu" else nn.Identity())
    # The capstone's settings (train_ddpg.py): lr 0.01, buffer 2000, batch 120, tau 0.01, always-noised actions.
    return Agent(actor, critic, 0.01, 0.01, ReplayBuffer(2000, N_STATE, N_ACTION), 120, gamma=gamma, tau=0.01,
                 eps=1, rng=rng)


def make_prep(inputs, train):
    if inputs == "l2":
        return normalize
    states = np.array([raw_state(train, ep, t) for ep in range(len(train["allocs_2"]))
                       for t in range(len(train["allocs_2"][0]))], dtype=np.float64)
    mu, sd = states.mean(0), states.std(0) + 1e-8
    return lambda st: ((np.asarray(st, dtype=np.float64) - mu) / sd).astype(np.float32)


def evaluate(agent, series, prep):
    n_eps, n_t = len(series["allocs_2"]), len(series["allocs_2"][0])
    agent.training_mode = False
    g = 0.0
    for ep in range(n_eps):
        for t in range(n_t):
            st = raw_state(series, ep, t)
            g += reward(st, action_mapper(agent.choose_action(prep(st)))) * EVAL_GAMMA ** t
    agent.training_mode = True
    return g / n_eps


def critic_is_dead(agent, states):
    """True when the ReLU critic outputs exactly 0 for every (state, actor(state)) pair."""
    with torch.no_grad():
        s = torch.as_tensor(np.asarray(states, dtype=np.float32))
        return bool((agent.critic(torch.cat([s, agent.actor(s)], 1)) == 0).all())


def run(job):
    variant, gamma, seed, episodes = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, test = load_series(TRAIN), load_series(TEST)
    prep = make_prep(VARIANTS[variant][2], train)
    n_eps, n_t = len(train["allocs_2"]), len(train["allocs_2"][0])
    agent = build(variant, gamma, rng)
    train_states = [prep(raw_state(train, ep, t)) for ep in range(n_eps) for t in range(n_t)]
    dead_at_start = critic_is_dead(agent, train_states)
    curve = []
    for episode in range(1, episodes + 1):  # the loop of train_ddpg.py
        if (episode - 1) % 10 == 0:
            curve.append(evaluate(agent, test, prep))
        ep = episode % n_eps
        for t in range(n_t):
            st = raw_state(train, ep, t)
            s = prep(st)
            s_n, term = (prep(raw_state(train, ep, t + 1)), False) if t != n_t - 1 else (s, True)
            a = agent.choose_action(s)
            agent.memory.store_transition(s, a, reward(st, action_mapper(a)), term, s_n)
            agent.step_cnt += 1
            if agent.step_cnt > agent.batch_size:
                agent.learn()
    curve.append(evaluate(agent, test, prep))
    return dict(variant=variant, gamma=gamma, seed=seed, curve=curve, final=float(np.mean(curve[-5:])),
                best=float(max(curve)), dead_at_start=dead_at_start, dead_at_end=critic_is_dead(agent, train_states))


def heuristics():
    test = load_series(TEST)
    n_eps, n_t = len(test["allocs_2"]), len(test["allocs_2"][0])
    work = np.array([s.crb_needed for s in SERVICE_SET])

    def uniform(st):
        return [np.full(N_SERVICE, 1 / N_SERVICE)] * (N_RSU + 1) + [0.5]

    def proportional(st):
        c = np.asarray(st[:N_RSU * N_SERVICE], dtype=float).reshape(N_RSU, N_SERVICE)
        brb = [r / r.sum() if r.sum() > 0 else np.full(N_SERVICE, 1 / N_SERVICE) for r in c]
        need = c.sum(0) * work
        return brb + [need / need.sum() if need.sum() > 0 else np.full(N_SERVICE, 1 / N_SERVICE), 0.5]

    out = {}
    for name, pol in (("uniform", uniform), ("proportional", proportional)):
        per_ep = [sum(reward(raw_state(test, ep, t), pol(raw_state(test, ep, t))) * EVAL_GAMMA ** t for t in range(n_t))
                  for ep in range(n_eps)]
        out[name] = dict(mean=float(np.mean(per_ep)), per_episode=per_ep)
    return out


def dead_rate(n=1000):
    """Share of fresh capstone initialisations whose critic is dead on the training states."""
    torch.set_num_threads(1)
    train = load_series(TRAIN)
    states = [normalize(raw_state(train, ep, t)) for ep in range(len(train["allocs_2"])) for t in range(40)]
    dead = 0
    for seed in range(n):
        torch.manual_seed(10_000 + seed)
        dead += critic_is_dead(build("original", 0.98, np.random.default_rng(seed)), states)
    return dead / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", default="results/diagnosis")
    p.add_argument("--add-missing", action="store_true", help="run only configurations missing from the saved results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    saved = json.loads((out / "open_loop.json").read_text()) if args.add_missing else None
    have = {(r["variant"], r["gamma"], r["seed"]) for r in saved["runs"]} if saved else set()
    jobs = [(v, g, s, args.episodes) for v, g in RUNS for s in range(args.seeds) if (v, g, s) not in have]
    with ProcessPoolExecutor(args.workers) as pool:
        dead_future = None if saved else pool.submit(dead_rate)
        runs = (saved["runs"] if saved else []) + list(pool.map(run, jobs))
        rate = saved["dead_rate_at_init"] if saved else dead_future.result()
    result = dict(heuristics=saved["heuristics"] if saved else heuristics(), dead_rate_at_init=rate, runs=runs,
                  episodes=args.episodes)
    (out / "open_loop.json").write_text(json.dumps(result, indent=1))

    h = result["heuristics"]
    print(f"heuristics (test, discount 0.98): uniform {h['uniform']['mean']:.1f}, proportional {h['proportional']['mean']:.1f}")
    print(f"original critic dead at initialisation: {rate:.1%} of 1000 initialisations")
    rng = np.random.default_rng(0)
    print(f"{'variant':12s} {'gamma':>5s} {'final (95% CI over seeds)':>30s} {'best':>7s}  dead at start / end   final of live seeds")
    for v, g in RUNS:
        rs = [r for r in runs if r["variant"] == v and r["gamma"] == g]
        f = np.array([r["final"] for r in rs])
        lo, hi = np.percentile(rng.choice(f, (10000, len(f))).mean(1), [2.5, 97.5])
        live = [r["final"] for r in rs if not r["dead_at_start"]]
        print(f"{v:12s} {g:5.2f} {f.mean():8.1f} [{lo:6.1f}, {hi:6.1f}]           {np.mean([r['best'] for r in rs]):7.1f}  "
              f"{sum(r['dead_at_start'] for r in rs):2d} / {sum(r['dead_at_end'] for r in rs):2d} of {len(rs)}"
              f"        {np.mean(live) if live else float('nan'):7.1f}")


if __name__ == "__main__":
    main()

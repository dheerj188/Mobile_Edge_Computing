"""Train TD3 on the closed-loop environment and log the evaluation return.

    .venv/bin/python train_td3.py --gamma 0.98 --seed 0 --out runs/td3/g98_s0
    .venv/bin/python train_td3.py --gamma 0 --seed 0 --out runs/td3/g0_s0      # the myopic learner
    .venv/bin/python train_td3.py --grid --env route_aware=1 --out runs/td3/grid_g98_s0
    .venv/bin/python train_td3.py --hybrid --env c_mig=0.5 --out runs/td3/hyb_g98_s0  # RL migrates, a rule splits
    .venv/bin/python train_td3.py --hybrid threshold --grid --env group_obs=1 --out runs/td3/hyb_thr_s0

LLM-guided variants (threshold hybrid only): `--shaping phi.py` trains on potential-based shaped rewards with
the `potential(s)` defined in phi.py; `--anchor policy.py` starts from and stays near the `policy(s)` in
policy.py (behaviour cloning, then a TD3+BC-style penalty with weight `--anchor-weight`).

Training episodes use seeds 10,000,000 + seed x 100,000 + episode, clear of the test episodes (EVAL_SEEDS),
the LLM searches' training (800,000+) and validation (900,000+) seeds. `--legacy-seeds` uses the old
seed x 100,000 + episode, which runs before 2026-11-20 used; for seed 0 it overlaps EVAL_SEEDS from episode 1000.

Environment settings are passed as name=value, e.g. `--env c_mig=0.5 backhaul=0.2`; tuples as
comma-separated values, e.g. `--grid --env exit_weights=0.7,0.1,0.1,0.1`. `--grid` uses the 2D grid.
Whatever gamma the agent is trained with, the evaluation return is discounted with 0.98.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from mec.baselines import heuristic
from mec.closed_loop import ClosedLoopEnv, Config
from mec.grid import GridConfig, GridEnv
from mec.hybrid import HybridEnv, ResidualEnv
from mec.llm_policy import load_policy, thresholds, to_action
from mec.capstone_ddpg import CapstoneDDPG
from mec.ppo import PPO
from mec.sac import SAC
from mec.shaping import ShapedEnv
from mec.td3 import TD3

# All agents share one interface (act / random_action / store / update / actor) and one training loop.
ALGOS = {
    "td3": TD3,
    "ddpg": lambda **kw: TD3(n_critics=1, delay=1, smooth=0.0, **kw),  # DDPG with the three fixes
    "ddpg_capstone": CapstoneDDPG,  # the capstone's original DDPG
    "sac": SAC,
    "ppo": PPO,
}
NO_WARMUP = {"ppo", "ddpg_capstone"}  # on-policy, or learning from the first batch as in the capstone

EVAL_SEEDS = range(1000, 1020)  # held-out episodes, shared by every agent and baseline
EVAL_GAMMA = 0.98
TRAIN_SEED_BASE = 10_000_000


def episode_seed(seed, ep, legacy=False):
    return seed * 100_000 + ep if legacy else TRAIN_SEED_BASE + seed * 100_000 + ep


def evaluate(agent, env, seeds=EVAL_SEEDS):
    """Mean discounted return of the greedy policy, and the mean of each info field per slot."""
    returns, log = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        g, t, done = 0.0, 0, False
        while not done:
            obs, r, done, _, info = env.step(agent.act(obs))
            g += EVAL_GAMMA ** t * r
            t += 1
            log.append(info)
        returns.append(g)
    return float(np.mean(returns)), {k: float(np.mean([i[k] for i in log])) for k in log[0]}


def make_env(env_kw, grid=False, hybrid=False):
    """hybrid: False (full control), how the agent's migration action is read ("fraction" / "threshold";
    True = "fraction"), "residual" (corrections to the triage split plus migration fractions), or "oracle"
    (migration fractions; the per-slot oracle splits)."""
    env = GridEnv(**env_kw) if grid else ClosedLoopEnv(**env_kw)
    if hybrid == "residual":
        return ResidualEnv(env)
    if hybrid == "oracle":  # the agent migrates (fractions), the per-slot oracle splits
        return HybridEnv(env, "fraction", split="oracle")
    return HybridEnv(env, "fraction" if hybrid is True else hybrid) if hybrid else env


def train(gamma, seed, episodes, env_kw, out=None, eval_every=50, warmup=2000, quiet=False, grid=False, hybrid=False,
          shaping=None, anchor=None, anchor_weight=2.5, bc_steps=1000, eval_seeds=EVAL_SEEDS, legacy_seeds=False,
          algo="td3", init_actor=None, **agent_kw):
    """shaping: Python source of `potential(s)` (threshold hybrid only).
    anchor: Python source of `policy(s)` (threshold hybrid), or "rule:<split>:<migration>", e.g. "rule:triage:late"
            (full control): the agent is pretrained on and kept near that policy (TD3+BC-style penalty), or
            "init" (with init_actor): kept near the warm-started policy.
    init_actor: actor.pt of a trained fraction-hybrid TD3 run to start a residual-control agent from (no random
            warmup; pass freeze_actor=<critic updates> to let the critic learn before the actor moves)."""
    torch.set_num_threads(1)  # small networks: threads only add overhead
    env, eval_env = make_env(env_kw, grid, hybrid), make_env(env_kw, grid, hybrid)
    rule_anchor = bool(anchor) and anchor.startswith("rule:")
    if shaping or (anchor and not rule_anchor and anchor != "init"):
        assert hybrid == "threshold", "shaping and LLM-policy anchoring are defined for the threshold hybrid"
    if rule_anchor:
        assert not hybrid and not shaping, "a rule anchor gives full-control actions"
    if anchor == "init":
        assert hybrid == "residual", 'anchor="init" anchors a warm-started residual agent to its starting policy'
    if shaping:
        env = ShapedEnv(env, shaping, grid, gamma=EVAL_GAMMA)  # only the training env; evaluation uses the true reward
    n_act = env.action_space.shape[0]
    if algo in NO_WARMUP:
        warmup = 0
    agent = ALGOS[algo](gamma=gamma, seed=seed, n_obs=env.observation_space.shape[0], n_act=n_act,
                        n_split=env.n_split, anchor_weight=anchor_weight if anchor else 0.0, **agent_kw)
    if init_actor:
        assert hybrid == "residual" and algo == "td3", "warm starts are defined for residual-control TD3"
        agent.warm_start_residual(torch.load(init_actor))
        warmup = 0
    if anchor == "init":  # stay near the warm-started policy (conservative fine-tuning)
        assert init_actor, 'anchor="init" needs init_actor'
        ref = copy.deepcopy(agent.actor).requires_grad_(False)

        def ref_action(o):
            with torch.no_grad():
                return ref(torch.as_tensor(o).unsqueeze(0))[0].numpy()
    elif rule_anchor:
        ref = heuristic(*anchor[len("rule:"):].split(":"))

        def ref_action(o):  # the rule reads the environment's current state, which `o` describes
            return np.asarray(ref(env.unwrapped), dtype=np.float32)
    else:
        ref = load_policy(anchor) if anchor else None

        def ref_action(o):
            return to_action(thresholds(ref, o, grid, n_act))

    history, t0, steps, log = [], time.perf_counter(), 0, []
    for ep in range(episodes + 1):
        if ep % eval_every == 0:
            g, info = evaluate(agent, eval_env, eval_seeds)
            train_stats = {}
            if log:  # what the shaping term looked like since the last evaluation
                tr, sh = np.array(log).T
                train_stats = dict(train_true_reward=float(tr.mean()), train_shaping_mean=float(sh.mean()),
                                   train_shaping_std=float(sh.std()), train_shaping_abs=float(np.abs(sh).mean()))
                log = []
            history.append(dict(episode=ep, steps=steps, seconds=time.perf_counter() - t0, eval_return=g, **info,
                                **train_stats))
            if not quiet:
                print(f"gamma={gamma} seed={seed} episode {ep:5d}  return {g:7.1f}  migrations/slot {info['migrations']:.2f}  "
                      f"remote {info['remote']:.1f}  backlog {info['backlog']:.1f}  [{history[-1]['seconds']:.0f}s]", flush=True)
        if ep == episodes:
            break
        obs, _ = env.reset(seed=episode_seed(seed, ep, legacy_seeds))
        done = False
        while not done:
            a_ref = ref_action(obs) if ref else None
            if steps >= warmup:
                action = agent.act(obs, explore=True)
            elif ref:  # fill the buffer around the reference policy instead of at random
                action = np.clip(a_ref + agent.rng.normal(0, 0.1, n_act), 0, 1).astype(np.float32)
            else:
                action = agent.random_action()
            next_obs, r, done, _, info = env.step(action)
            agent.store(obs, action, r, done, next_obs, anchor=a_ref)
            if shaping:
                log.append((info["true_reward"], info["shaping"]))
            obs, steps = next_obs, steps + 1
            if ref and steps == warmup:
                agent.bc_pretrain(bc_steps)
            if steps >= warmup:
                agent.update()
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(agent.actor.state_dict(), out / "actor.pt")
        with open(out / "history.json", "w") as f:
            json.dump(dict(algo=algo, gamma=gamma, seed=seed, grid=grid, hybrid=hybrid, env=env_kw, agent=agent_kw,
                           shaping=shaping, anchor=anchor, anchor_weight=anchor_weight if anchor else None,
                           legacy_seeds=legacy_seeds, init_actor=str(init_actor) if init_actor else None,
                           history=history), f, indent=1)
    return history


def parse_env(pairs, grid=False):
    """['c_mig=0.5', 'exit_weights=0.7,0.1,0.1,0.1', 'route_aware=1'] -> typed Config / GridConfig values."""
    fields = (GridConfig if grid else Config).__dataclass_fields__
    out = {}
    for k, v in (p.split("=", 1) for p in pairs):
        if k not in fields:
            raise SystemExit(f"unknown environment setting {k!r}; choose from {', '.join(fields)}")
        kind = fields[k].type
        out[k] = (tuple(float(x) for x in v.split(",")) if kind is tuple else v.lower() in ("1", "true", "yes")
                  if kind is bool else v if kind is str else kind(v))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", default="td3", choices=sorted(ALGOS))
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--out", default=None)
    p.add_argument("--env", nargs="*", default=[], metavar="NAME=VALUE")
    p.add_argument("--grid", action="store_true", help="use the 2D street grid instead of the corridor")
    p.add_argument("--hybrid", nargs="?", const="fraction", default=False, choices=["fraction", "threshold", "residual", "oracle"],
                   help="the agent decides migrations only (as fractions or thresholds); the triage rule splits")
    p.add_argument("--shaping", default=None, help="file with `potential(s)`: potential-based reward shaping")
    p.add_argument("--anchor", default=None, help="file with `policy(s)` (threshold hybrid) or rule:<split>:<migration> (full control): start from it and stay near it")
    p.add_argument("--anchor-weight", type=float, default=2.5, help="TD3+BC alpha: larger trusts the critic more")
    p.add_argument("--legacy-seeds", action="store_true", help="training seeds of runs before 2026-11-20")
    p.add_argument("--eval-every", type=int, default=50, help="episodes between evaluations (for the learning curve)")
    args = p.parse_args()
    read = lambda f: f if f and f.startswith("rule:") else Path(f).read_text() if f else None  # noqa: E731
    train(args.gamma, args.seed, args.episodes, parse_env(args.env, args.grid), args.out, grid=args.grid,
          hybrid=args.hybrid, shaping=read(args.shaping), anchor=read(args.anchor), anchor_weight=args.anchor_weight,
          legacy_seeds=args.legacy_seeds, eval_every=args.eval_every, algo=args.algo)


if __name__ == "__main__":
    main()

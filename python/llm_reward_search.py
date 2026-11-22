"""Evolve a reward-shaping potential with an LLM, scored by what TD3 learns from it (Eureka-style).

Fixed for every candidate: the environment and its true reward (c_mig, c_backlog), gamma = 0.98, the state and
action spaces (threshold hybrid), TD3 and its settings, the training budget and seeds, and the fitness measure.
Evolved: only `potential(s)`. TD3 trains on r' = r + gamma Phi(s') - Phi(s), which leaves the optimal policy
unchanged (mec/shaping.py). Fitness = the trained policy's TRUE discounted return on validation episodes
(VAL_SEEDS), never the shaped return. The test episodes (EVAL_SEEDS) are not used here.

    .venv/bin/python llm_reward_search.py --grid --env c_mig=0.5 group_obs=1 --out runs/llm_reward/grid_cm05
    .venv/bin/python llm_reward_search.py --grid --env c_mig=0.5 group_obs=1 --dry-run --episodes 20 --out runs/llm_reward/dry

The best potential is written to <out>/best_potential.py, for full-length runs with `train_td3.py --shaping`.
"""
import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from llm_search import GRID_TEXT, Proposer, Refused
from mec.grid import GridConfig
from mec.llm_policy import PolicyError, check_code
from train_td3 import parse_env, train

VAL_SEEDS = list(range(900_000, 900_010))
GAMMA = 0.98

STATE_TEXT = GRID_TEXT.replace("1. Your policy returns a threshold", "1. The agent returns a threshold") \
    .replace("`policy(s)` gets a dict `s` holding the same information the RL agents observe:",
             "`potential(s)` gets a dict `s` holding exactly what the agent observes:") \
    .replace("\nReturn a list of 12 floats in the order of s[\"groups\"].", "") \
    .replace("- s[\"groups\"]: the 12 groups in the order you must return thresholds, each",
             "- s[\"groups\"]: the 12 migration groups (the agent's 12 action values), each")
assert STATE_TEXT.count("The agent returns") == 1 and "potential(s)" in STATE_TEXT

SYSTEM = """\
You are designing a reward-shaping potential for a reinforcement-learning agent. The agent is TD3 (an
off-policy actor-critic method); it controls service migration in a vehicular edge computing simulator. Its
action each slot is the 12 migration thresholds described below. The agent is always judged on the true
objective; your potential changes only the training signal it learns from.

{system_text}

## Costs in this run
c_mig = {c_mig}, c_backlog = {c_backlog}. A typical slot has 25-35 reward; an episode's discounted return is
about 1,250.

## How your potential is used
TD3 trains on the shaped reward r' = r + 0.98 * Phi(s') - Phi(s), where Phi is your `potential(s)`, s' the next
state and Phi = 0 after the last slot. Shaping of this form never changes which policy is optimal (Ng, Harada
and Russell, 1999); it changes how quickly and how reliably the agent finds it. A good potential estimates how
much true reward is still to come from state s, so that the long-term effect of a decision (for example a
migration whose cost or benefit appears one or two slots later) shows up in the slot where it is made. Phi is
clipped to [-1000, 1000].

## How candidates are scored
Each potential is used to train TD3 from scratch for {episodes} episodes, with {n_seeds} random seeds. The trained
policy is then run on {n_val} validation episodes with the TRUE reward, and its mean discounted return is the
score. The untrained agent starts close to a threshold of 1.0 for every group, the best fixed rule. The row
"no shaping" (Phi = 0) is plain TD3. With {n_seeds} seeds, differences under about 15 are likely noise.

## Writing a potential
- Define `def potential(s):` returning a number. It is called once per slot.
- Plain Python only: no imports (the `math` module is available as `math`), no I/O, no randomness, no
  attributes or names starting with an underscore, no try/except, no classes. Decide from `s` alone.
- Keep it short and explainable.

## Your answer
Return JSON with "candidates": a list of new potentials, each {{"idea": one sentence, "code": the full Python
source}}."""


def _job(args):
    code, seed, env_kw, episodes, eval_every = args
    warnings.filterwarnings("ignore")
    try:
        return train(GAMMA, seed, episodes, env_kw, eval_every=eval_every, quiet=True, grid=True, hybrid="threshold",
                     shaping=code, eval_seeds=VAL_SEEDS)
    except PolicyError as e:
        return str(e)
    except Exception as e:  # noqa: BLE001 - written code can fail in any way; report it to the proposer
        return f"{type(e).__name__}: {e}"


def evaluate_many(codes, env_kw, seeds, episodes, eval_every, pool):
    """Train every (candidate, seed) pair at once, so all workers stay busy; one result per candidate."""
    futures = {}
    for i, code in enumerate(codes):
        if code is not None:
            try:
                check_code(code, "potential")
            except PolicyError as e:
                futures[i] = str(e)
                continue
        futures[i] = [pool.submit(_job, (code, s, env_kw, episodes, eval_every)) for s in seeds]
    return [summarise(f if isinstance(f, str) else [x.result() for x in f], code)
            for code, f in zip(codes, (futures[i] for i in range(len(codes))))]


def evaluate(code, env_kw, seeds, episodes, eval_every, pool):
    return evaluate_many([code], env_kw, seeds, episodes, eval_every, pool)[0]


def summarise(res, code):
    if isinstance(res, str):
        return dict(error=res)
    errors = [r for r in res if isinstance(r, str)]
    if errors:
        return dict(error=errors[0])
    final = [h[-1] for h in res]
    keys = ("migrations", "forced", "remote", "backlog", "violations", "users")
    out = dict(scores=[f["eval_return"] for f in final], score=float(np.mean([f["eval_return"] for f in final])),
               curve=[float(np.mean([h[i]["eval_return"] for h in res])) for i in range(len(res[0]))],
               diag={k: float(np.mean([f[k] for f in final])) for k in keys})
    if code is not None:
        stats = [x for h in res for x in h if "train_shaping_abs" in x]
        out["shaping"] = {k: float(np.mean([x[k] for x in stats]))
                          for k in ("train_true_reward", "train_shaping_mean", "train_shaping_std", "train_shaping_abs")}
    return out


def table(rows, base):
    lines = ["| id | round | idea | score | per seed | vs no shaping | curve (episode 0 -> end) | migrations/slot | "
             "forced/slot | remote/slot | backlog | violation rate | shaping mean / std / mean abs (true r per step) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted((p for p in rows if "score" in p), key=lambda p: -p["score"]):
        g, sh = p["diag"], p.get("shaping")
        shs = (f"{sh['train_shaping_mean']:+.2f} / {sh['train_shaping_std']:.2f} / {sh['train_shaping_abs']:.2f} "
               f"({sh['train_true_reward']:.1f})") if sh else "-"
        lines.append(f"| {p['id']} | {p['round']} | {p['idea']} | {p['score']:.1f} | "
                     f"{', '.join(f'{x:.0f}' for x in p['scores'])} | {p['score'] - base:+.1f} | "
                     f"{' -> '.join(f'{x:.0f}' for x in p['curve'])} | {g['migrations']:.2f} | {g['forced']:.2f} | "
                     f"{g['remote']:.1f} | {g['backlog']:.1f} | {g['violations'] / max(g['users'], 1e-9):.3f} | {shs} |")
    return "\n".join(lines)


def user_message(rows, base, top_k, n_new):
    ok = sorted((p for p in rows if "score" in p and p["code"]), key=lambda p: -p["score"])
    failed = [p for p in rows if "error" in p][-6:]
    parts = ["## Results so far (score = true discounted return of the trained policy on the validation episodes)",
             table(rows, base), "", f"## Code of the best {top_k} potentials"]
    for p in ok[:top_k]:
        parts += [f"### {p['id']} (score {p['score']:.1f}): {p['idea']}", "```python", p["code"].rstrip(), "```"]
    if failed:
        parts += ["", "## Recent candidates that failed to run"] + [f"- {p['id']}: {p['error']}" for p in failed]
    parts += ["", f"Propose {n_new} new potentials. Make them different from each other and from what has been tried: "
              "refine the best, and also test at least one different idea."]
    return "\n".join(parts)


class DryProposer:
    def __init__(self, seed=0):
        self.rng, self.spent = np.random.default_rng(seed), 0.0

    def __call__(self, message, n_new):
        out = []
        for _ in range(n_new):
            a, b = np.round(self.rng.normal(0, 2, 2), 2)
            out.append(dict(idea=f"linear in backlog ({a}) and crossed candidates ({b})",
                            code=f"def potential(s):\n    return {a} * sum(s['backlog']) + {b} * sum(g['across'] for g in s['groups'])\n"))
        return "dry run", out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", action="store_true", required=True, help="(the search is set up for the grid)")
    p.add_argument("--env", nargs="*", default=[], metavar="NAME=VALUE")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--per-round", type=int, default=4)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--budget-usd", type=float, default=3.0)
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env_kw = parse_env(args.env, True)
    assert env_kw.get("group_obs"), "use --env group_obs=1 (the threshold hybrid's observation)"
    cfg = GridConfig(**env_kw)
    seeds = list(range(args.seeds))
    system = SYSTEM.format(system_text=STATE_TEXT, c_mig=cfg.c_mig, c_backlog=cfg.c_backlog, episodes=args.episodes,
                           n_seeds=args.seeds, n_val=len(VAL_SEEDS))
    (out / "system_prompt.txt").write_text(system)
    proposer = DryProposer() if args.dry_run else Proposer(system, effort=args.effort, log_path=out / "api_calls.jsonl")

    rows, path = [], out / "candidates.jsonl"
    if args.resume and path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        calls = out / "api_calls.jsonl"
        if calls.exists():
            proposer.spent = sum(json.loads(x)["cost_usd"] for x in calls.read_text().splitlines() if x.strip())
        print(f"resuming: {len(rows)} candidates, ${proposer.spent:.2f} spent", flush=True)
    else:
        path.write_text("")
    done = {x["id"] for x in rows}

    def add(row):
        rows.append(row)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        msg = f"score {row['score']:.1f}" if "score" in row else f"error: {row['error']}"
        print(f"round {row['round']}  {row['id']:10s} {msg}  | {row['idea'][:90]}", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        if "no_shaping" not in done:
            add(dict(id="no_shaping", round=0, idea="plain TD3 (Phi = 0)", code="",
                     **evaluate(None, env_kw, seeds, args.episodes, args.eval_every, pool)))
        base = next(x for x in rows if x["id"] == "no_shaping")["score"]
        for r in range(1, args.rounds + 1):
            prop_path = out / f"round_{r:02d}_proposals.json"
            if prop_path.exists():
                cands = json.loads(prop_path.read_text())["candidates"]
            else:
                if proposer.spent + 1.0 > args.budget_usd:
                    print(f"stopping: spent ${proposer.spent:.2f} of ${args.budget_usd:.2f}")
                    break
                message = user_message(rows, base, args.top_k, args.per_round)
                (out / f"round_{r:02d}_prompt.md").write_text(message)
                for attempt in range(3):  # intermittent declines: retry the identical request twice
                    try:
                        summary, cands = proposer(message, args.per_round)
                        break
                    except Refused as e:
                        print(f"  round {r}: {e} (attempt {attempt + 1} of 3)", flush=True)
                        if attempt == 2:
                            (out / "STOPPED").write_text(f"round {r}: {e} (3 attempts)\n")
                            raise SystemExit(f"stopping: Claude {e} three times")
                        time.sleep(20)
                prop_path.write_text(json.dumps(dict(thinking_summary=summary, candidates=cands), indent=1))
            todo = [(i, c) for i, c in enumerate(cands) if f"r{r}c{i}" not in done]
            results = evaluate_many([c["code"] for _, c in todo], env_kw, seeds, args.episodes, args.eval_every, pool)
            for (i, c), res in zip(todo, results):
                add(dict(id=f"r{r}c{i}", round=r, idea=c["idea"], code=c["code"], **res))
    best = max((x for x in rows if "score" in x), key=lambda x: x["score"])
    if best["code"]:
        (out / "best_potential.py").write_text(best["code"])
    final = dict(best_id=best["id"], best_idea=best["idea"], best_score=best["score"], no_shaping=base,
                 spent_usd=round(proposer.spent, 4), minutes=round((time.time() - t0) / 60, 1))
    (out / "final.json").write_text(json.dumps(final, indent=1))
    print(f"\nbest: {best['id']} score {best['score']:.1f} vs no shaping {base:.1f}; spent ${proposer.spent:.2f}")


if __name__ == "__main__":
    main()

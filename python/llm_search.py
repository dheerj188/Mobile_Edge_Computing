"""LLM as the policy-improvement step: policy iteration over migration policies written as code.

Each round: evaluate the current policies by rolling them out on training episodes (policy evaluation),
show Claude the results and the best policies' code, and let it propose new policies (policy
improvement). The held-out test episodes (EVAL_SEEDS) are used once, at the end, for the best policy.

    .venv/bin/python llm_search.py --grid --env c_mig=0.5 --out runs/llm/grid_cm05            # planning
    .venv/bin/python llm_search.py --grid --env c_mig=0.5 --objective myopic --out runs/llm/...  # gamma = 0
    .venv/bin/python llm_search.py --grid --dry-run --out runs/llm/dry                          # no API calls

Needs Anthropic API credentials (ANTHROPIC_API_KEY, or an `ant auth login` profile) unless --dry-run.
Spend is tracked from each response's token usage and the search stops before --budget-usd is passed.

Interruptions: an API call that fails for a temporary reason (no network after the Mac slept, rate limit,
server error) is retried for up to about 30 minutes. `--resume` continues a stopped search from its output
folder: finished rounds and the spend so far are read back, and a round whose proposals were already received
is evaluated without asking Claude again.
"""
import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from mec.closed_loop import Config
from mec.grid import GridConfig
from mec.llm_policy import RULE_CODE, PolicyError, check_code, run_episode
from train_td3 import EVAL_SEEDS, parse_env

MODEL = "claude-opus-5-5"
PRICE = dict(input=4.00, output=20.00, cache_write=5.00, cache_read=0.20)  # USD per million tokens (Opus 5.5)
TRAIN_SEED0 = 800_000  # training episodes: disjoint from EVAL_SEEDS (1000-1019) and from TD3's training seeds
WORST_CASE_CALL = 1.0  # USD reserved before each call, so a call never pushes spend past the budget

GRID_TEXT = """\
## The system
- Map: five 5 km x 5 km zones in a plus shape. Our edge server A is in the middle; neighbour servers N, E, S
  and W surround it. Each zone has 4 RSUs (radio cells).
- Vehicles start trips at random intersections inside A (about 6 new trips per 1.5-minute slot, about 31
  vehicles under A at a time). They drive on one-way streets along a fixed shortest route to an exit on one
  side (N, E, S or W, equally likely), turn only at intersections, and leave at the exit. Some routes leave
  A, come back into A and leave again. Speeds are 24-40 km/h (0.6-1.0 km per slot). Each vehicle runs one
  of 3 services: service 1 uploads 4 Mb and needs 0.5 Gcycles, service 2 6 Mb / 0.6, service 3 8 Mb / 0.8.
- Each vehicle's service instance lives on one server, its host. Every trip starts hosted on A.
- An episode is 40 slots.

## One slot
1. Your policy returns a threshold theta (in slots, clipped to [-1, 3]) for each of 12 migration groups,
   one per (direction d in N, E, S, W) x (service k in 1, 2, 3).
2. Candidates of group (d, k): instances of service k hosted on A whose vehicle is already in zone d, or is
   in A and expected to cross into d within 2 slots. "Expected" uses the vehicle's current heading, as if
   it drove straight on; it may still turn. Each candidate has a time to the edge (tte) in slots: positive
   means slots until it leaves A, negative means it crossed |tte| slots of driving ago. Every candidate
   with tte < theta is migrated to d in this slot.
3. A fixed rule (not yours) then splits A's bandwidth and compute among the users that are still served.
4. Each vehicle's delay = upload time + compute time + 0.1 s per zone hop between its zone and its host
   (A to a neighbour: 1 hop; neighbour to neighbour: 2). Its utility is 1 if delay < 0.35 s, falling
   linearly to 0 at 0.5 s, and 0 above 0.5 s or when it gets no resources.
5. Reward = sum of utilities - c_mig x migrations - c_backlog x tasks queued on A.

## Migration trade-offs
- A migrating instance is down in the slot it is migrated (utility 0 for that vehicle) and costs c_mig.
  From the next slot it is served by the neighbour.
- If the vehicle then ends up in a different neighbour zone (it turned), the network moves the instance
  again automatically: another lost slot and another c_mig. These are counted as "forced" migrations.
- A vehicle that drives back into A while hosted on a neighbour stays there and pays 1 hop of backhaul.
- An instance not migrated while its vehicle is in a neighbour zone is served by A across 1 hop
  (+0.1 s, which often pushes the delay over 0.5 s) and keeps using A's compute, which A's other users need.
- Each neighbour has its own background load; how much compute it has free for us is in the state.

## The state your policy sees
`policy(s)` gets a dict `s` holding the same information the RL agents observe:
- s["t"]: fraction of the episode elapsed, 0 to 1.
- s["backlog"]: compute tasks queued on A, per service [k1, k2, k3].
- s["free_crb"]: {"N": x, "E": x, "S": x, "W": x}, compute blocks each neighbour has free for us (of 100).
- s["vehicles_A_rsu"]: 4 lists (one per RSU of A) of vehicle counts per service.
- s["vehicles_zone"]: {"N": [k1, k2, k3], ...}, our vehicles in each neighbour zone, per service.
- s["instances_on"]: {"A": [k1, k2, k3], "N": [...], "E": [...], "S": [...], "W": [...]}, instances hosted on each server.
- s["leaving"]: {"N": {"within_1": n, "within_2": n, "across": n}, ...}: instances hosted on A whose vehicle
  is expected to leave A towards that side within 1 / 2 slots, or is already across.
- s["groups"]: the 12 groups in the order you must return thresholds, each
  {"direction": "N", "service": 1, "across": n, "within_1": n, "within_1_to_2": n}: the group's
  candidates already across (tte < 0), with 0 <= tte < 1, and with 1 <= tte < 2.
Return a list of 12 floats in the order of s["groups"]."""

CORRIDOR_TEXT = """\
## The system
- A one-way road of 10 km. Our edge server A covers 0-5 km (RSUs 1-5); the next server B covers 5-10 km
  (RSUs 6-10). Vehicles enter in the first km (about 5 per 1.5-minute slot, about 31 under A at a time),
  drive at 24-40 km/h (0.6-1.0 km per slot) and leave at 10 km. Each runs one of 3 services: service 1
  uploads 4 Mb and needs 0.5 Gcycles, service 2 6 Mb / 0.6, service 3 8 Mb / 0.8.
- Each vehicle's service instance lives on A or B. Every vehicle starts hosted on A.
- An episode is 40 slots.

## One slot
1. Your policy returns a threshold theta (in slots, clipped to [-1, 3]) for each of 3 migration groups, one
   per service.
2. Candidates of service k: instances of service k hosted on A whose vehicle is less than 2 slots from the
   end of A's coverage (5 km) or already past it. Each has a time to the edge (tte) in slots: positive means
   slots until it reaches 5 km, negative means it passed 5 km |tte| slots of driving ago. Every candidate
   with tte < theta is migrated to B in this slot.
3. A fixed rule (not yours) then splits A's bandwidth and compute among the users that are still served.
4. Each vehicle's delay = upload time + compute time + 0.1 s if its host is not the server of its zone.
   Its utility is 1 if delay < 0.35 s, falling linearly to 0 at 0.5 s, and 0 above 0.5 s or when it gets no
   resources.
5. Reward = sum of utilities - c_mig x migrations - c_backlog x tasks queued on A.

## Migration trade-offs
- A migrating instance is down in the slot it is migrated (utility 0 for that vehicle) and costs c_mig.
  From the next slot it is served by B.
- An instance not migrated while its vehicle is past 5 km is served by A across the backhaul (+0.1 s, which
  often pushes the delay over 0.5 s) and keeps using A's compute, which A's other users need.
- An instance migrated before its vehicle reaches 5 km is served by B across the backhaul until it crosses.
- B has its own background load; how much compute it has free for us is in the state.

## The state your policy sees
`policy(s)` gets a dict `s` holding the same information the RL agents observe:
- s["t"]: fraction of the episode elapsed, 0 to 1.
- s["backlog"]: compute tasks queued on A, per service [k1, k2, k3].
- s["free_crb_B"]: compute blocks B has free for us (of 100).
- s["vehicles_rsu"]: 10 lists (RSUs 1-10; 1-5 are A's) of vehicle counts per service.
- s["instances_on"]: {"A": [k1, k2, k3], "B": [k1, k2, k3]}, instances hosted on each server.
- s["leaving_A"]: {"within_1": n, "within_2": n}, instances hosted on A with tte < 1 and tte < 2 (both
  include those already past 5 km).
- s["groups"]: the 3 groups in the order you must return thresholds, each {"direction": "B", "service": k}.
Return a list of 3 floats in the order of s["groups"]."""

SYSTEM = """\
You are the policy-improvement step of a reinforcement-learning loop for a vehicular edge computing
simulator. The simulator is a Markov decision process; a policy maps the current state to an action; the
objective is {objective_text} Each round you see how earlier policies scored on a fixed set of training
episodes, and you propose new policies, written as Python, which are then evaluated by running them in the
simulator. You never see the test episodes.

{system_text}

## Costs in this run
c_mig = {c_mig}, c_backlog = {c_backlog}.

## Writing a policy
- Define `def policy(s):` returning the list of thresholds described above. It is called once per slot.
- Plain Python only: no imports (the `math` module is available as `math`), no I/O, no randomness, no
  attributes or names starting with an underscore, no try/except, no classes. Keep it stateless: decide
  from `s` alone.
- Keep each policy short and explainable; a reader should be able to say why each line is there.
- A constant threshold of 1.0 for every group is the best fixed rule found so far (migrate an instance once
  its vehicle is less than one slot from the edge). Its score is in the table.

## Your answer
Return JSON with "candidates": a list of new policies, each {{"idea": one sentence, "code": the full Python
source}}."""

OBJECTIVE_TEXT = {
    "return": "the mean discounted return over a 40-slot episode (discount 0.98 per slot). Decisions have "
              "consequences in later slots: where an instance is hosted carries over, and so do queued tasks.",
    "myopic": "the mean one-slot reward: each policy is scored on the states that the constant-threshold rule "
              "visits, by the reward of its action in that slot only. What happens in later slots does not "
              "count.",
}

# No free-text reasoning field: asking for the model's reasoning in the answer is declined as
# "reasoning_extraction". The reasoning is read from summarized thinking blocks instead.
SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {"type": "array", "items": {
            "type": "object",
            "properties": {"idea": {"type": "string"}, "code": {"type": "string"}},
            "required": ["idea", "code"], "additionalProperties": False}},
    },
    "required": ["candidates"], "additionalProperties": False,
}


class Refused(Exception):
    pass


# ---- evaluation (policy evaluation step) -------------------------------------------------------
def _episode(job):
    code, seed, env_kw, grid, objective = job
    warnings.filterwarnings("ignore")
    try:
        return run_episode(code, seed, env_kw, grid, objective)
    except PolicyError as e:
        return str(e)
    except Exception as e:  # noqa: BLE001 - a written policy can fail in any way; report it to the proposer
        return f"{type(e).__name__}: {e}"


def evaluate(code, seeds, env_kw, grid, objective, pool):
    """Scores per seed and mean diagnostics, or an error string."""
    try:
        check_code(code)
    except PolicyError as e:
        return dict(error=str(e))
    res = list(pool.map(_episode, [(code, s, env_kw, grid, objective) for s in seeds]))
    errors = [r for r in res if isinstance(r, str)]
    if errors:
        return dict(error=errors[0])
    scores = [s for s, _ in res]
    diag = {k: float(np.mean([d[k] for _, d in res])) for k in res[0][1]}
    return dict(scores=scores, score=float(np.mean(scores)), diag=diag)


# ---- proposals (policy improvement step) -------------------------------------------------------
def table(pool_rows, rule_scores):
    lines = ["| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | "
             "remote/slot | backlog | violation rate | mean theta |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted((p for p in pool_rows if "score" in p), key=lambda p: -p["score"]):
        d = np.array(p["scores"]) - np.array(rule_scores)
        g = p["diag"]
        lines.append(f"| {p['id']} | {p['round']} | {p['idea']} | {p['score']:.2f} | {d.mean():+.2f} +/- "
                     f"{d.std(ddof=1) / np.sqrt(len(d)):.2f} | {g['migrations']:.2f} | {g['forced']:.2f} | "
                     f"{g['remote']:.1f} | {g['backlog']:.1f} | {g['violations'] / max(g['users'], 1e-9):.3f} | "
                     f"{g['theta_mean']:.2f} |")
    return "\n".join(lines)


def user_message(pool_rows, rule_scores, top_k, n_new, n_seeds, objective):
    ok = sorted((p for p in pool_rows if "score" in p), key=lambda p: -p["score"])
    failed = [p for p in pool_rows if "error" in p][-6:]
    parts = [f"## Results so far ({n_seeds} training episodes; score = "
             + ("mean discounted return" if objective == "return" else "mean one-slot reward on the rule's states")
             + "; 'rule' = constant theta 1.0)", table(pool_rows, rule_scores), "", f"## Code of the best {top_k}"]
    for p in ok[:top_k]:
        parts += [f"### {p['id']} (score {p['score']:.2f}): {p['idea']}", "```python", p["code"].rstrip(), "```"]
    if failed:
        parts += ["", "## Recent candidates that failed to run"]
        parts += [f"- {p['id']}: {p['error']}" for p in failed]
    parts += ["", f"Propose {n_new} new policies. Make them different from each other and from what has been "
              "tried: refine the current best, and also test at least one different idea. Differences smaller than "
              "about two standard errors are likely noise."]
    return "\n".join(parts)


class Proposer:
    def __init__(self, system, model=MODEL, effort="high", log_path=None):
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.system, self.model, self.effort, self.log_path = system, model, effort, log_path
        self.spent = 0.0

    def cost(self, usage):
        return (usage.input_tokens * PRICE["input"] + usage.output_tokens * PRICE["output"]
                + (usage.cache_creation_input_tokens or 0) * PRICE["cache_write"]
                + (usage.cache_read_input_tokens or 0) * PRICE["cache_read"]) / 1e6

    def _request(self, message):
        with self.client.beta.messages.stream(
            model=self.model, max_tokens=32000, system=self.system,
            messages=[{"role": "user", "content": message}],
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        ) as stream:
            return stream.get_final_message()

    def _request_with_retries(self, message, waits=(30, 60, 120, 300, 600, 600)):
        """Retry temporary failures (network gone after sleep, rate limits, overload, server errors)."""
        import httpx2
        a = self.anthropic
        for attempt in range(len(waits) + 1):
            try:
                return self._request(message)
            except (a.APIConnectionError, a.APITimeoutError, a.RateLimitError, a.InternalServerError) as e:
                reason = f"{type(e).__name__}: {getattr(e, 'message', e)}"
            except httpx2.TransportError as e:  # the connection dropped mid-stream (not wrapped by the SDK)
                reason = f"{type(e).__name__}: {e}"
            except a.APIStatusError as e:
                if e.status_code < 500 and e.status_code != 529:
                    raise  # a bad request or an auth problem will not fix itself
                reason = f"HTTP {e.status_code}: {e.message}"
            if attempt == len(waits):
                raise RuntimeError(f"giving up after {attempt + 1} attempts; last error {reason}")
            print(f"  temporary API failure ({reason}); retrying in {waits[attempt]}s", flush=True)
            time.sleep(waits[attempt])

    def __call__(self, message, n_new):
        t0 = time.time()
        response = self._request_with_retries(message)
        cost = self.cost(response.usage)
        self.spent += cost
        details = getattr(response, "stop_details", None)
        record = dict(time=time.strftime("%H:%M:%S"), seconds=round(time.time() - t0, 1), model=response.model,
                      request_id=getattr(response, "_request_id", None), stop_reason=response.stop_reason,
                      refusal_category=getattr(details, "category", None) if details else None,
                      input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens,
                      cost_usd=round(cost, 4), spent_usd=round(self.spent, 4))
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        print(f"  Claude: {record['seconds']}s, {record['input_tokens']} in / {record['output_tokens']} out, "
              f"${cost:.3f} (total ${self.spent:.2f}), stop: {response.stop_reason}", flush=True)
        if response.stop_reason == "refusal":
            raise Refused(f"declined ({record['refusal_category']}): {getattr(details, 'explanation', '')}")
        if response.stop_reason == "max_tokens":
            raise RuntimeError("the proposal hit max_tokens; no usable answer")
        summary = "\n\n".join(b.thinking for b in response.content if b.type == "thinking" and b.thinking)
        text = next(b.text for b in response.content if b.type == "text")
        return summary, json.loads(text)["candidates"][:n_new]


class DryProposer:
    """No API calls: proposes constant per-direction thresholds near the best, to test the loop for free."""

    def __init__(self, n_groups, seed=0):
        self.n_groups, self.rng, self.spent = n_groups, np.random.default_rng(seed), 0.0

    def __call__(self, message, n_new):
        out = []
        for _ in range(n_new):
            theta = np.round(np.clip(1.0 + self.rng.normal(0, 0.4, self.n_groups), -1, 3), 2).tolist()
            out.append(dict(idea=f"constant thresholds {theta[:3]}...",
                            code=f"def policy(s):\n    return {theta}\n"))
        return "dry run: random constant thresholds around 1.0", out


# ---- the loop ----------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", action="store_true")
    p.add_argument("--env", nargs="*", default=[], metavar="NAME=VALUE")
    p.add_argument("--objective", choices=["return", "myopic"], default="return")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--per-round", type=int, default=4)
    p.add_argument("--top-k", type=int, default=4, help="best policies whose code is shown each round")
    p.add_argument("--train-episodes", type=int, default=12)
    p.add_argument("--budget-usd", type=float, default=10.0)
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--dry-run", action="store_true", help="no API calls; random proposals")
    p.add_argument("--resume", action="store_true", help="continue a stopped search in --out")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env_kw = parse_env(args.env, args.grid)
    cfg = (GridConfig if args.grid else Config)(**env_kw)
    n_groups = 12 if args.grid else 3
    seeds = [TRAIN_SEED0 + i for i in range(args.train_episodes)]
    system = SYSTEM.format(objective_text=OBJECTIVE_TEXT[args.objective], system_text=GRID_TEXT if args.grid else CORRIDOR_TEXT,
                           c_mig=cfg.c_mig, c_backlog=cfg.c_backlog)
    (out / "system_prompt.txt").write_text(system)

    if args.dry_run:
        proposer = DryProposer(n_groups)
    else:
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or Path.home().joinpath(".config", "anthropic").exists()):
            raise SystemExit("No Anthropic API credentials found. Set ANTHROPIC_API_KEY (see the Console) or run "
                             "`ant auth login`, or use --dry-run.")
        proposer = Proposer(system, effort=args.effort, log_path=out / "api_calls.jsonl")

    rows, pool_path = [], out / "candidates.jsonl"
    if args.resume and pool_path.exists():
        rows = [json.loads(line) for line in pool_path.read_text().splitlines() if line.strip()]
        calls = out / "api_calls.jsonl"
        if calls.exists():
            proposer.spent = sum(json.loads(line)["cost_usd"] for line in calls.read_text().splitlines() if line.strip())
        print(f"resuming: {len(rows)} candidates evaluated, ${proposer.spent:.2f} spent so far", flush=True)
    else:
        pool_path.write_text("")
    done_ids = {x["id"] for x in rows}

    def add(row):
        rows.append(row)
        with open(pool_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    with ProcessPoolExecutor(args.workers) as pool:
        # Round 0: the constant-threshold rules, so the proposer sees the landscape it starts from.
        for th in (1.0, 0.0, 0.5, 1.5, 2.0):
            cid = "rule" if th == 1.0 else f"const_{th}"
            if cid in done_ids:
                continue
            code = RULE_CODE if th == 1.0 else f"def policy(s):\n    return [{th} for _ in s['groups']]\n"
            res = evaluate(code, seeds, env_kw, args.grid, args.objective, pool)
            add(dict(id=cid, round=0, idea=f"constant threshold {th}", code=code, **res))
            print(f"round 0  {cid:10s} score {res['score']:.2f}", flush=True)
        rule_scores = next(x for x in rows if x["id"] == "rule")["scores"]

        for r in range(1, args.rounds + 1):
            proposals_path = out / f"round_{r:02d}_proposals.json"
            if proposals_path.exists():  # resuming: this round's proposals were already received
                cands = json.loads(proposals_path.read_text())["candidates"]
                if all(f"r{r}c{i}" in done_ids for i in range(len(cands))):
                    continue
            else:
                if proposer.spent + WORST_CASE_CALL > args.budget_usd:
                    print(f"stopping: spent ${proposer.spent:.2f} of the ${args.budget_usd:.2f} budget")
                    break
                message = user_message(rows, rule_scores, args.top_k, args.per_round, len(seeds), args.objective)
                (out / f"round_{r:02d}_prompt.md").write_text(message)
                # Occasional declines of these (benign) requests are intermittent: the same conversation shape is
                # accepted in most rounds. Retry the identical request twice; stop if all three are declined.
                for attempt in range(3):
                    try:
                        summary, cands = proposer(message, args.per_round)
                        break
                    except Refused as e:
                        print(f"  round {r}: {e} (attempt {attempt + 1} of 3)", flush=True)
                        if attempt == 2:
                            (out / "STOPPED").write_text(f"round {r}: {e} (3 attempts)\n")
                            raise SystemExit(f"stopping: Claude {e} three times")
                        time.sleep(20)
                (out / f"round_{r:02d}_thinking_summary.txt").write_text(summary)
                proposals_path.write_text(json.dumps(dict(thinking_summary=summary, candidates=cands), indent=1))
                print(f"round {r}: {len(cands)} proposals", flush=True)
            for i, c in enumerate(cands):
                if f"r{r}c{i}" in done_ids:
                    continue
                res = evaluate(c["code"], seeds, env_kw, args.grid, args.objective, pool)
                add(dict(id=f"r{r}c{i}", round=r, idea=c["idea"], code=c["code"], **res))
                msg = f"score {res['score']:.2f} ({res['score'] - rows[0]['score']:+.2f} vs rule)" if "score" in res else f"error: {res['error']}"
                print(f"round {r}  r{r}c{i}  {msg}  | {c['idea'][:90]}", flush=True)

        # Final: the best policy on training episodes, evaluated once on the held-out test episodes.
        best = max((x for x in rows if "score" in x), key=lambda x: x["score"])
        test = {name: evaluate(code, list(EVAL_SEEDS), env_kw, args.grid, "return", pool)
                for name, code in (("best", best["code"]), ("rule", RULE_CODE))}
    d = np.array(test["best"]["scores"]) - np.array(test["rule"]["scores"])
    lo, hi = np.percentile(np.random.default_rng(0).choice(d, (10000, len(d))).mean(1), [2.5, 97.5])
    final = dict(best_id=best["id"], best_idea=best["idea"], best_code=best["code"], train_score=best["score"],
                 objective=args.objective, env=env_kw, grid=args.grid, spent_usd=round(proposer.spent, 4),
                 test_return=test["best"]["score"], test_return_rule=test["rule"]["score"],
                 test_diff=float(d.mean()), test_diff_ci=[float(lo), float(hi)], test_wins=float((d > 0).mean()),
                 test_returns=test["best"]["scores"], test_returns_rule=test["rule"]["scores"], test_diag=test["best"]["diag"])
    (out / "final.json").write_text(json.dumps(final, indent=1))
    print(f"\nbest: {best['id']} ({best['idea']})\ntest return {final['test_return']:.1f} vs rule "
          f"{final['test_return_rule']:.1f}: {final['test_diff']:+.1f} [{lo:+.1f}, {hi:+.1f}], wins "
          f"{final['test_wins']:.0%} of episodes; spent ${proposer.spent:.2f}")


if __name__ == "__main__":
    main()

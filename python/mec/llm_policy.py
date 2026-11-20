"""Policies written as code (by an LLM) for the hybrid environment, and their evaluation.

A policy is Python source that defines `policy(s)`. `s` is a dict built from the observation vector, so a
written policy sees exactly what the RL agent on the same environment sees (`state_view`). It returns one
threshold theta (in slots) per migration group; the hybrid wrapper ("threshold" mode) migrates the group's
candidates whose time to the edge is below theta. Splits come from the triage rule, as for the RL hybrid.

Two objectives:
  "return"  mean discounted return of the policy's own rollouts (gamma = 0.98): the planning objective.
  "myopic"  mean one-slot reward r(s, pi(s)) over the states visited by the constant-theta=1 rule, never
            following pi: the contextual-bandit objective, the analogue of training with gamma = 0.
"""
import ast
import math

import numpy as np

from .closed_loop import ClosedLoopEnv
from .grid import GROUP_HOST, GROUP_SERVICE, N_OBS as GRID_N_OBS, ZONE_NAMES, GridEnv
from .hybrid import THETA_HI, THETA_LO, HybridEnv

GAMMA = 0.98
RULE_CODE = '''def policy(s):
    # The best fixed rule: migrate an instance once its vehicle is less than 1 slot from the edge.
    return [1.0 for _ in s["groups"]]
'''
DIRS = [ZONE_NAMES[h] for h in (1, 2, 3, 4)]


def make_hybrid(env_kw, grid):
    if grid:
        env_kw = dict(env_kw, group_obs=True)
        return HybridEnv(GridEnv(**env_kw), "threshold")
    return HybridEnv(ClosedLoopEnv(**env_kw), "threshold")


# ---- the state a written policy sees ------------------------------------------------------------
def _counts(x, scale):
    return np.rint(np.asarray(x) * scale).astype(int).tolist()


def state_view(obs, grid):
    """The observation vector as a readable dict (counts de-normalised). Same information, nothing added."""
    o = np.asarray(obs, dtype=np.float64)
    if grid:
        assert len(o) == GRID_N_OBS + 36, "the grid policy needs group_obs=True"
        lv = np.rint(o[42:54] * 10).reshape(4, 3).astype(int)
        grp = np.rint(o[59:95] * 5).reshape(12, 3).astype(int)
        return {
            "t": float(o[58]),
            "backlog": _counts(o[39:42], 15),
            "free_crb": {d: float(o[54 + i] * 100) for i, d in enumerate(DIRS)},
            "vehicles_A_rsu": np.rint(o[0:12] * 5).reshape(4, 3).astype(int).tolist(),
            "vehicles_zone": {d: _counts(o[12 + 3 * i:15 + 3 * i], 5) for i, d in enumerate(DIRS)},
            "instances_on": {z: _counts(o[24 + 3 * i:27 + 3 * i], 15) for i, z in enumerate("ANESW")},
            "leaving": {d: {"within_1": int(lv[i, 0]), "within_2": int(lv[i, 1]), "across": int(lv[i, 2])}
                        for i, d in enumerate(DIRS)},
            "groups": [{"direction": ZONE_NAMES[h], "service": int(k) + 1, "across": int(g[0]),
                        "within_1": int(g[1]), "within_1_to_2": int(g[2])}
                       for h, k, g in zip(GROUP_HOST, GROUP_SERVICE, grp)],
        }
    assert len(o) == 43
    return {
        "t": float(o[42]),
        "backlog": _counts(o[36:39], 15),
        "free_crb_B": float(o[41] * 100),
        "vehicles_rsu": np.rint(o[0:30] * 5).reshape(10, 3).astype(int).tolist(),
        "instances_on": {"A": _counts(o[30:33], 15), "B": _counts(o[33:36], 15)},
        "leaving_A": {"within_1": int(round(o[39] * 10)), "within_2": int(round(o[40] * 10))},
        "groups": [{"direction": "B", "service": k + 1} for k in range(3)],
    }


# ---- running written code -----------------------------------------------------------------------
SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                 for n in ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max",
                           "min", "range", "reversed", "round", "sorted", "sum", "tuple", "zip", "isinstance")}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals",
                   "locals", "vars", "input", "breakpoint", "type", "object", "super", "memoryview", "help"}


class PolicyError(Exception):
    pass


def check_code(code, name="policy"):
    """Reject anything a pure decision function does not need (imports, I/O, dunder access)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise PolicyError(f"syntax error: {e}") from None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncFunctionDef,
                             ast.Await, ast.Yield, ast.YieldFrom, ast.ClassDef, ast.Try, ast.Raise, ast.Delete)):
            raise PolicyError(f"not allowed: {type(node).__name__} (line {getattr(node, 'lineno', '?')})")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise PolicyError(f"not allowed: attribute {node.attr!r}")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in FORBIDDEN_NAMES):
            raise PolicyError(f"not allowed: name {node.id!r}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body):
        raise PolicyError(f"the code must define a top-level function `{name}(s)`")
    return compile(tree, f"<{name}>", "exec")


def load_function(code, name):
    namespace = {"__builtins__": SAFE_BUILTINS, "math": math}
    exec(check_code(code, name), namespace)  # noqa: S102 - checked above, restricted builtins
    return namespace[name]


def load_policy(code):
    return load_function(code, "policy")


def thresholds(fn, obs, grid, n_groups):
    out = fn(state_view(obs, grid))
    try:
        theta = np.asarray(out, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise PolicyError(f"policy must return a list of {n_groups} numbers, got {type(out).__name__}") from None
    if len(theta) != n_groups:
        raise PolicyError(f"policy must return {n_groups} thresholds, got {len(theta)}")
    if not np.isfinite(theta).all():
        raise PolicyError("policy returned a non-finite threshold")
    return np.clip(theta, THETA_LO, THETA_HI)


def to_action(theta):
    return (theta - THETA_LO) / (THETA_HI - THETA_LO)


# ---- evaluation ---------------------------------------------------------------------------------
INFO_KEYS = ("users", "migrations", "forced", "remote", "utility", "violations", "backlog")


def run_episode(code, seed, env_kw, grid, objective="return"):
    """One training or test episode of a written policy. Returns its score and per-slot diagnostics."""
    env = make_hybrid(env_kw, grid)
    n_groups = env.action_space.shape[0]
    fn = load_policy(code)
    obs, _ = env.reset(seed=seed)
    g, t, done, log, theta_log = 0.0, 0, False, [], []
    rule_a = to_action(np.ones(n_groups))
    while not done:
        theta = thresholds(fn, obs, grid, n_groups)
        theta_log.append(theta)
        if objective == "myopic":
            # Score pi on the rule's state distribution; the episode itself follows the rule.
            g += float(env.unwrapped.evaluate(env.full_action(to_action(theta)))[0])
            obs, _, done, _, info = env.step(rule_a)
        else:
            obs, r, done, _, info = env.step(to_action(theta))
            g += GAMMA ** t * r
        t += 1
        log.append({k: info.get(k, 0.0) for k in INFO_KEYS})
    score = g / t if objective == "myopic" else g
    diag = {k: float(np.mean([x[k] for x in log])) for k in INFO_KEYS}
    diag["theta_mean"] = float(np.mean(theta_log))
    diag["theta_std_over_time"] = float(np.std(theta_log, axis=0).mean())
    return score, diag

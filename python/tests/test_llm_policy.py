"""Tests of policies written as code: what they see, what they may run, and how they are scored."""
import warnings

import numpy as np
import pytest

from mec.baselines import heuristic, run_episode as run_heuristic
from mec.closed_loop import ClosedLoopEnv
from mec.grid import GridEnv
from mec.llm_policy import RULE_CODE, PolicyError, check_code, load_policy, make_hybrid, run_episode, state_view

warnings.filterwarnings("ignore")


@pytest.mark.parametrize("grid", [False, True])
def test_rule_code_reproduces_the_threshold_rule(grid):
    """The written rule (theta = 1 everywhere) gives exactly the returns of triage:w1."""
    for seed in (1000, 1001):
        ours, _ = run_episode(RULE_CODE, seed, {}, grid)
        env = GridEnv(group_obs=True) if grid else ClosedLoopEnv()
        assert ours == pytest.approx(run_heuristic(env, heuristic("triage", "w1"), seed)["return"], rel=1e-12)


def test_grid_state_view_matches_the_simulator():
    env = make_hybrid({}, True)
    obs, _ = env.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(20):
        s, p, u = state_view(obs, True), env.unwrapped._prep(), env.unwrapped
        assert len(s["groups"]) == 12 and [g["direction"] for g in s["groups"][::3]] == ["N", "E", "S", "W"]
        for g, idx in zip(s["groups"], p["cand"]):
            t = p["tte"][idx]
            assert (g["across"], g["within_1"], g["within_1_to_2"]) == ((t < 0).sum(), ((0 <= t) & (t < 1)).sum(), (t >= 1).sum())
        hosted = np.bincount(u.host * 3 + u.svc, minlength=15).reshape(5, 3)
        assert [s["instances_on"][z] for z in "ANESW"] == hosted.tolist()
        assert s["backlog"] == u.backlog.astype(int).tolist()
        assert s["free_crb"]["N"] == pytest.approx(100 - u.bg[0], abs=1e-3)
        obs, *_ = env.step(rng.random(12))


def test_corridor_state_view_matches_the_simulator():
    env = make_hybrid({}, False)
    obs, _ = env.reset(seed=3)
    for _ in range(10):
        s, u = state_view(obs, False), env.unwrapped
        p = u._prep()
        assert np.array(s["vehicles_rsu"]).sum() == len(u.pos)
        assert s["instances_on"]["A"] == p["count"][:, :, 0].sum(0).astype(int).tolist()
        assert len(s["groups"]) == 3
        obs, *_ = env.step(np.full(3, 0.5))


@pytest.mark.parametrize("code, message", [
    ("import os\ndef policy(s):\n    return [1.0]*12", "Import"),
    ("def policy(s):\n    return open('x').read()", "open"),
    ("def policy(s):\n    return s.__class__", "__class__"),
    ("def policy(s):\n    return __import__('os')", "__import__"),
    ("def f(s):\n    return [1.0]", r"policy\(s\)"),
    ("def policy(s)\n    return 1", "syntax"),
    ("def policy(s):\n    try:\n        return [1.0]\n    except Exception:\n        return [0.0]", "Try"),
])
def test_unsafe_or_broken_code_is_rejected(code, message):
    with pytest.raises(PolicyError, match=message):
        check_code(code)


def test_policies_have_only_math_and_safe_builtins():
    fn = load_policy("def policy(s):\n    return [math.sqrt(4.0) - 1.0, min(1, 2), len(s)]")
    assert fn({"a": 1}) == [1.0, 1, 1]
    with pytest.raises(NameError):
        load_policy("def policy(s):\n    return [print(1)]")({})


@pytest.mark.parametrize("bad, message", [
    ("return [1.0] * 5", "must return 12"),
    ("return 'abc'", "list of 12 numbers"),
    ("return [float('nan')] * 12", "non-finite"),
])
def test_bad_outputs_are_reported(bad, message):
    with pytest.raises(PolicyError, match=message):
        run_episode(f"def policy(s):\n    {bad}\n", 1000, {}, True)


def test_myopic_objective_scores_the_rules_states():
    """Under 'myopic' the episode follows the rule, so the rule's myopic score is its mean slot reward,
    and any policy is scored on exactly the same states."""
    env = make_hybrid({}, True)
    env.reset(seed=1000)
    rewards, done = [], False
    while not done:
        _, r, done, _, _ = env.step(np.full(12, 0.5))
        rewards.append(r)
    score, _ = run_episode(RULE_CODE, 1000, {}, True, "myopic")
    assert score == pytest.approx(np.mean(rewards), rel=1e-12)
    never, d = run_episode("def policy(s):\n    return [-1.0] * 12\n", 1000, {}, True, "myopic")
    assert d["users"] == pytest.approx(run_episode(RULE_CODE, 1000, {}, True, "myopic")[1]["users"])  # same states
    assert never != score

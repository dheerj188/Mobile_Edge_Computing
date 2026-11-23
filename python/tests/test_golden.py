"""Golden numbers: the results the report relies on must not change when the code is reorganised.

The fixture is written by tools/make_golden.py. If a test here fails after a refactor, the refactor changed
results (often by reordering random draws or arithmetic); fix the refactor rather than the fixture, unless
the change of numbers is intended and understood.

The TD3 traces are exact on the machine and library versions that recorded them (see README); on another
machine tiny floating-point differences can grow during training, so that test may need re-recording there.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

warnings.filterwarnings("ignore")

GOLD = json.loads((Path(__file__).parent / "fixtures" / "golden.json").read_text())


def test_grid_dynamics():
    from tools.make_golden import grid_trajectory
    ours, gold = grid_trajectory(), GOLD["grid_trajectory"]
    np.testing.assert_allclose(ours["obs"], gold["obs"], rtol=1e-6)
    assert ours["reward"] == pytest.approx(gold["reward"], rel=1e-12)
    for a, b in zip(ours["info"], gold["info"]):
        assert {k: a[k] for k in b} == pytest.approx(b, rel=1e-12)


def test_best_rules_on_the_test_episodes():
    from tools.make_golden import rule_tables
    ours = rule_tables()
    for k, v in GOLD["rule_tables"].items():
        assert ours[k] == pytest.approx(v, rel=1e-12), k


def test_hybrid_action_formats():
    from tools.make_golden import hybrid_returns
    ours = hybrid_returns()
    for k, v in GOLD["hybrid"].items():
        assert ours[k] == pytest.approx(v, rel=1e-12), k


def test_written_policy_evaluator():
    from tools.make_golden import written_policy
    ours = written_policy()
    for k, v in GOLD["written"].items():
        assert ours[k] == pytest.approx(v, rel=1e-12), k


def test_td3_training_is_unchanged():
    """With --legacy-seeds, training reproduces the runs made before the seeds were moved."""
    from tools.make_golden import td3_traces
    ours = td3_traces()
    for k, v in GOLD["td3"].items():
        assert ours[k] == pytest.approx(v, rel=1e-9), k


def test_td3_with_shaping_and_anchoring_is_unchanged():
    from tools.make_golden import td3_llm_traces
    ours = td3_llm_traces()
    for k, v in GOLD["td3_llm"].items():
        assert ours[k] == pytest.approx(v, rel=1e-9), k

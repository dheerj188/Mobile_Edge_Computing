"""Tests of the agents compared in the proposal (DDPG original and fixed, TD3, SAC, PPO) on the closed loop."""
import warnings

import numpy as np
import pytest
import torch

from mec.closed_loop import ClosedLoopEnv
from train_td3 import ALGOS, NO_WARMUP, make_env, train

warnings.filterwarnings("ignore")


def make_agent(algo, env, gamma=0.98):
    kw = {} if algo == "ddpg_capstone" else dict(hidden=32)
    if algo == "ppo":
        kw["rollout"] = 64
    return ALGOS[algo](gamma=gamma, seed=0, n_obs=env.observation_space.shape[0], n_act=env.action_space.shape[0],
                       n_split=env.n_split, **kw)


@pytest.mark.parametrize("algo", sorted(ALGOS))
@pytest.mark.parametrize("hybrid", [False, "fraction"])
def test_actions_are_valid_and_learning_changes_the_policy(algo, hybrid):
    env = make_env({}, False, hybrid)
    agent = make_agent(algo, env)
    obs, _ = env.reset(seed=0)
    n_split = env.n_split
    for explore in (False, True):
        a = agent.act(obs, explore=explore)
        assert a.shape == env.action_space.shape and np.isfinite(a).all()
        assert ((a >= 0) & (a <= 1)).all()
        if n_split and algo != "ddpg_capstone":  # the capstone's sigmoid outputs are normalised by the env
            assert np.allclose(a[:n_split].reshape(-1, 3).sum(1), 1, atol=1e-4)
    before = [p.clone() for p in agent.actor.parameters()]
    for _ in range(200):
        a = agent.act(obs, explore=True) if algo in NO_WARMUP else agent.random_action()
        obs2, r, done, _, _ = env.step(a)
        agent.store(obs, a, r, done, obs2)
        obs = obs2 if not done else env.reset(seed=1)[0]
        if algo in NO_WARMUP or agent.n_stored >= 64:
            if algo not in NO_WARMUP:
                agent.batch = 32
            agent.update()
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.actor.parameters()))


def test_ddpg_is_td3_with_one_critic_no_smoothing_and_no_delay():
    agent = make_agent("ddpg", ClosedLoopEnv())
    assert len(agent.critics) == 1 and agent.delay == 1 and agent.smooth == 0.0


@pytest.mark.parametrize("algo", sorted(ALGOS))
def test_every_algorithm_trains_through_the_common_loop(algo):
    kw = {} if algo == "ddpg_capstone" else dict(hidden=32)
    if algo == "ppo":
        kw["rollout"] = 128
    hist = train(0.98, 0, 6, {"c_mig": 0.5}, eval_every=3, warmup=100, quiet=True, hybrid="fraction",
                 algo=algo, eval_seeds=[1000, 1001], **kw)
    assert len(hist) == 3 and all(np.isfinite(h["eval_return"]) for h in hist)
    assert all(f"delay_{k}" in hist[-1] for k in (1, 2, 3))


def test_per_service_delays_follow_the_capstone_convention():
    """Users with no resources count as 0.5 s; served users count with their delay."""
    from mec.closed_loop import service_delays
    n = np.zeros((2, 3, 2))
    delay = np.full((2, 3, 2), np.inf)
    n[0, 0, 0], delay[0, 0, 0] = 2, 0.3  # two served users of service 1 at 0.3 s
    n[1, 0, 1], delay[1, 0, 1] = 1, np.inf  # one unserved user of service 1
    d = service_delays(n, delay, np.array([1.0, 0, 0]))  # and one migrating user of service 1
    assert d["delay_1"] == pytest.approx((2 * 0.3 + 0.5 + 0.5) / 4)
    assert d["delay_2"] == 0.0 and d["delay_3"] == 0.0


def test_residual_control_at_zero_correction_is_the_hybrid():
    from mec.hybrid import HybridEnv, ResidualEnv
    hyb, res = HybridEnv(ClosedLoopEnv(c_mig=0.5)), ResidualEnv(ClosedLoopEnv(c_mig=0.5))
    rng = np.random.default_rng(0)
    hyb.reset(seed=3), res.reset(seed=3)
    for _ in range(40):
        mig = rng.uniform(0, 1, 3)
        r1, r2 = hyb.step(mig)[1], res.step(np.concatenate([np.full(res.n_corr, 0.5), mig]))[1]
        assert r1 == pytest.approx(r2)


def test_residual_corrections_stay_on_the_simplex_and_can_revive_a_zero_share():
    from mec.hybrid import ResidualEnv
    env = ResidualEnv(ClosedLoopEnv())
    base = np.tile([1.0, 0.0, 0.0], 6)
    out = env.correct(base, np.tile([0.0, 1.0, 1.0], 6))
    assert np.allclose(out.reshape(-1, 3).sum(1), 1) and (out >= 0).all() and (out.reshape(-1, 3)[:, 1] > 0).all()
    assert np.allclose(env.correct(base, np.full(18, 0.5)), base)


def test_rule_anchor_trains_full_control():
    hist = train(0.98, 0, 4, {"c_mig": 0.5}, eval_every=2, warmup=60, quiet=True, anchor="rule:triage:late",
                 eval_seeds=[1000], hidden=32, batch=32)
    assert len(hist) == 3 and all(np.isfinite(h["eval_return"]) for h in hist)

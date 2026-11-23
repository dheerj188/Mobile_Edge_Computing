"""Tests of the closed-loop environment: API, determinism, bookkeeping and agreement with the capstone reward."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from mec import env as capstone
from mec.closed_loop import A, B, N_ACT, N_OBS, ZONE_LEN, ClosedLoopEnv
from mec.env import N_RSU, N_SERVICE


def random_action(rng):
    return rng.random(N_ACT)


def test_gymnasium_api():
    check_env(ClosedLoopEnv(), skip_render_check=True)
    obs, _ = ClosedLoopEnv().reset(seed=0)
    assert obs.shape == (N_OBS,)


def test_same_seed_same_trajectory():
    runs = []
    for _ in range(2):
        env, rng = ClosedLoopEnv(), np.random.default_rng(1)
        obs, _ = env.reset(seed=3)
        trace = [obs]
        done = False
        while not done:
            obs, r, done, _, _ = env.step(random_action(rng))
            trace += [obs, r]
        runs.append(np.concatenate([np.ravel(x) for x in trace]))
    np.testing.assert_array_equal(*runs)
    assert len(runs[0]) == N_OBS + 40 * (N_OBS + 1)


def test_evaluate_matches_step_and_does_not_step():
    env, rng = ClosedLoopEnv(), np.random.default_rng(0)
    env.reset(seed=0)
    for _ in range(40):
        actions = rng.random((8, N_ACT))
        before = (env.pos.copy(), env.host.copy(), env.backlog.copy(), env.t)
        predicted = env.evaluate(actions)
        for x, y in zip(before, (env.pos, env.host, env.backlog, env.t)):
            np.testing.assert_array_equal(x, y)
        _, r, _, _, _ = env.step(actions[3])
        assert r == predicted[3]


def test_bookkeeping():
    env, rng = ClosedLoopEnv(q_max=10_000), np.random.default_rng(0)
    env.reset(seed=1)
    for _ in range(40):
        a = random_action(rng)
        host, backlog = env.host.copy(), env.backlog.copy()
        survived = env.pos + env.vel < 2 * ZONE_LEN
        cand = (host == A) & (env.slots_to_edge() < env.cfg.mig_window)
        n_cand = np.array([(cand & (env.svc == k)).sum() for k in range(N_SERVICE)])
        hosted_a = np.array([((host == A) & (env.svc == k)).sum() for k in range(N_SERVICE)])
        _, _, _, _, info = env.step(a)
        n_mig = np.floor(a[-3:] * n_cand + 0.5)
        assert info["migrations"] == n_mig.sum()
        # Survivors keep their order. Hosts only ever change A -> B, and only for candidates.
        new_host = env.host[: survived.sum()]
        assert (new_host >= host[survived]).all()
        assert (new_host != host[survived]).sum() == (survived & cand).sum() - (new_host[cand[survived]] == A).sum()
        assert (env.host[survived.sum():] == A).all()  # arrivals start on A
        # q' = max(0, q + users - CRBs), where migrating instances are not users
        crb = np.floor(a[15:18] / a[15:18].sum() * env.cfg.crb_a + 1e-9)
        np.testing.assert_array_equal(env.backlog, np.maximum(0, backlog + hosted_a - n_mig - crb))
        assert info["violations"] <= info["users"] and 0 <= info["utility"] <= info["users"]


def test_migration_moves_the_instances_closest_to_the_edge():
    env = ClosedLoopEnv()
    env.reset(seed=5)
    a = np.concatenate([np.ones(18), [1.0, 0.0, 0.5]])
    tte, svc, host, vel, pos = env.slots_to_edge(), env.svc.copy(), env.host.copy(), env.vel.copy(), env.pos.copy()
    env.step(a)
    survived = pos + vel < 2 * ZONE_LEN
    new_host = env.host[: survived.sum()]
    cand = (host == A) & (tte < 2)
    # service 1: every candidate moved; service 2: none; nobody outside the window moved
    assert (new_host[(cand & (svc == 0))[survived]] == B).all()
    np.testing.assert_array_equal(new_host[(svc == 1)[survived]], host[(svc == 1) & survived])
    np.testing.assert_array_equal(new_host[(~cand)[survived]], host[~cand & survived])
    # service 3: half of the candidates, and they are the ones with the smallest time to the edge
    moved = (new_host == B) & (host[survived] == A) & (svc[survived] == 2)
    n3 = (cand & (svc == 2)).sum()
    assert moved.sum() == np.floor(0.5 * n3 + 0.5)
    if moved.any() and (cand & (svc == 2))[survived].sum() > moved.sum():
        left = (cand & (svc == 2))[survived] & ~moved
        assert tte[survived][moved].max() <= tte[survived][left].min()


def test_remote_service_pays_backhaul_and_migration_costs():
    kw = dict(c_backlog=0.0, bg_std=0.0, arrival_rate=2.0)  # light load, so that utilities are not all zero
    a = np.concatenate([np.ones(18), np.zeros(3)])
    r = {}
    for bh in (0.0, 0.1):
        env = ClosedLoopEnv(backhaul=bh, c_mig=0.0, **kw)
        env.reset(seed=2)
        env.host[:] = A  # everybody in B's zone is now served remotely by A
        env._cache = None
        r[bh] = env.evaluate(a)[0]
    assert r[0.1] < r[0.0]
    # With c_mig the reward drops by c_mig per migration, everything else equal.
    move = np.concatenate([np.ones(18), np.ones(3)])
    env0, env1 = ClosedLoopEnv(c_mig=0.0, **kw), ClosedLoopEnv(c_mig=0.3, **kw)
    env0.reset(seed=2), env1.reset(seed=2)
    n_mig = env0._resolve(move)["n_mig"].sum()
    assert n_mig > 0
    assert env0.evaluate(move)[0] - env1.evaluate(move)[0] == pytest.approx(0.3 * n_mig)


def test_backlog_is_cleared_before_current_users_are_served():
    env = ClosedLoopEnv(c_mig=0.0, bg_std=0.0)
    env.reset(seed=4)
    a = np.concatenate([np.ones(15), [0.0, 0.5, 0.5], np.zeros(3)])  # starve service 1
    hosted = ((env.host == A) & (env.svc == 0)).sum()
    assert hosted > 0
    env.step(a)
    assert env.backlog[0] == hosted and env.backlog[1] == 0
    # Next slot service 1 gets CRBs for its backlog only: the debt is paid but nobody gets compute.
    hosted2 = ((env.host == A) & (env.svc == 0)).sum()
    share = hosted / env.cfg.crb_a
    res = env._resolve(np.concatenate([np.ones(15), [share, (1 - share) / 2, (1 - share) / 2], np.zeros(3)]))
    assert res["backlog"][0, 0] == hosted2
    assert (res["utility"][0, :, 0, A] == 0).all()


@pytest.mark.parametrize("seed", range(5))
def test_reduces_to_the_capstone_reward(seed):
    """c_q = 0, no migration, everybody in A's zone and hosted on A: same reward as mec.env.reward."""
    env, rng = ClosedLoopEnv(c_backlog=0.0), np.random.default_rng(seed)
    env.reset(seed=seed)
    in_a = env.pos < ZONE_LEN
    env.pos, env.vel, env.svc = env.pos[in_a], env.vel[in_a], env.svc[in_a]
    env.host = np.full(in_a.sum(), A)
    env._cache = None
    counts = np.zeros((N_RSU, N_SERVICE), dtype=int)
    np.add.at(counts, ((env.pos // 1).astype(int), env.svc), 1)
    for _ in range(20):
        x = rng.uniform(0.05, 1, capstone.N_ACTION)
        x[-1] = 0.0  # no migration
        ours = env.evaluate(np.concatenate([x[:18], np.zeros(3)]))[0]
        theirs = capstone.reward(list(counts.ravel()) + [0, 0], capstone.action_mapper(x))
        assert ours == pytest.approx(theirs, abs=1e-9)


# ---- baselines and the TD3 agent ----------------------------------------------------------------
def test_heuristics_return_valid_actions_and_follow_their_migration_rule():
    from mec.baselines import MIGRATION, SPLIT, heuristic
    env = ClosedLoopEnv()
    env.reset(seed=0)
    for _ in range(10):
        tte, on_a = env.slots_to_edge(), env.host == A
        for split in SPLIT:
            for rule, limit in (("never", -np.inf), ("late", 0.0), ("edge", 1.0), ("all", 2.0)):
                a = heuristic(split, rule)(env)
                assert a.shape == (N_ACT,) and (a >= 0).all() and np.isfinite(a).all()
                assert env._resolve(a)["n_mig"].sum() == (on_a & (tte < limit)).sum()
        env.step(heuristic("triage", "late")(env))
    assert len(MIGRATION) == 4


def test_triage_split_is_the_best_crb_split_for_its_brb_split():
    """No random CRB split beats the exhaustive search, with BRBs and migrations held fixed."""
    from mec.baselines import heuristic
    env, rng = ClosedLoopEnv(q_max=10_000), np.random.default_rng(0)
    env.reset(seed=3)
    for _ in range(40):
        a = heuristic("triage", "late")(env)
        others = np.tile(a, (2000, 1))
        others[:, 15:18] = rng.dirichlet(np.ones(3), 2000)
        assert env.evaluate(a)[0] >= env.evaluate(others).max() - 1e-9
        env.step(a)


def test_oracle_is_at_least_as_good_as_every_heuristic_in_the_slot():
    import warnings
    from mec.baselines import MIGRATION, SPLIT, SlotOracle, heuristic
    warnings.filterwarnings("ignore")
    env = ClosedLoopEnv()
    env.reset(seed=1)
    oracle, tied = SlotOracle(iters=10, popsize=16), SlotOracle("late", iters=10, popsize=16)
    for _ in range(3):
        best = max(env.evaluate(heuristic(s, m)(env))[0] for s in SPLIT for m in MIGRATION)
        assert env.evaluate(oracle(env))[0] >= best
        a = tied(env)
        np.testing.assert_array_equal(a[-3:], MIGRATION["late"](env))  # the rule decides the migrations
        assert env.evaluate(a)[0] >= max(env.evaluate(heuristic(s, "late")(env))[0] for s in SPLIT)
        env.step(a)


@pytest.mark.parametrize("gamma", [0.0, 0.98])
def test_td3_acts_and_updates(gamma):
    import torch
    from mec.td3 import TD3
    agent, env = TD3(gamma=gamma, hidden=32, batch=16, seed=0), ClosedLoopEnv()
    obs, _ = env.reset(seed=0)
    for explore in (False, True, None):
        a = agent.random_action() if explore is None else agent.act(obs, explore=explore)
        assert a.shape == (N_ACT,) and np.allclose(a[:18].reshape(6, 3).sum(1), 1, atol=1e-5) and (0 <= a[18:]).all() and (a[18:] <= 1).all()
    for _ in range(40):
        a = agent.random_action()
        obs2, r, done, _, _ = env.step(a)
        agent.store(obs, a, r, done, obs2)
        obs = obs2
    before = [p.clone() for p in agent.actor.parameters()]
    for _ in range(4):
        agent.update()
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.actor.parameters()))


# ---- corridor golden numbers: recorded before the 2D grid was added, must never change ------------
def test_corridor_matches_golden_numbers():
    import json
    import warnings
    from pathlib import Path
    from mec.baselines import SlotOracle, heuristic, run_episode
    from mec.td3 import TD3
    warnings.filterwarnings("ignore")
    gold = json.loads((Path(__file__).parent / "fixtures" / "corridor_golden.json").read_text())

    env, rng = ClosedLoopEnv(), np.random.default_rng(0)
    obs, _ = env.reset(seed=7)
    np.testing.assert_allclose(obs, gold["trajectory"]["obs"][0], rtol=1e-6)
    for t in range(40):
        obs, r, _, _, info = env.step(rng.random(N_ACT))
        np.testing.assert_allclose(obs, gold["trajectory"]["obs"][t + 1], rtol=1e-6)
        assert r == pytest.approx(gold["trajectory"]["reward"][t], rel=1e-12)
        assert {k: info[k] for k in gold["trajectory"]["info"][t]} == pytest.approx(gold["trajectory"]["info"][t], rel=1e-12)
    for name, episodes in gold["heuristics"].items():
        for seed, expected in zip((1000, 1001, 1002), episodes):
            ours = run_episode(ClosedLoopEnv(), heuristic(*name.split(":")), seed)
            assert {k: ours[k] for k in expected} == pytest.approx(expected, rel=1e-12)
    ours = run_episode(ClosedLoopEnv(), SlotOracle("late", iters=5, popsize=16), 1000)
    assert {k: ours[k] for k in gold["oracle_late"][0]} == pytest.approx(gold["oracle_late"][0], rel=1e-12)
    agent = TD3(gamma=0.98, hidden=32, seed=0)
    np.testing.assert_allclose(agent.act(np.asarray(gold["trajectory"]["obs"][3], dtype=np.float32)), gold["td3"]["act"], rtol=1e-6)
    np.testing.assert_allclose(agent.random_action(), gold["td3"]["random"], rtol=1e-6)

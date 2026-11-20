"""Tests of the 2D street-grid environment: API, street rules, destinations, migrations and the reward."""
import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from mec import env as capstone
from mec import slot
from mec.closed_loop import ClosedLoopEnv
from mec.grid import (A, BLOCK, GROUP_HOST, GROUP_SERVICE, N_ACT, N_OBS, NEIGHBOURS, RSU_HOP, STREETS, GridEnv,
                      in_map, zone_of)

warnings.filterwarnings("ignore")  # CMA-ES warns about flat fitness: the reward is piecewise constant


def episode(env, seed, policy=None, rng_seed=0):
    """Yield (before, after, info) snapshots of every slot, with vehicles keyed by their id."""
    rng = np.random.default_rng(rng_seed)
    env.reset(seed=seed)
    done = False
    while not done:
        before = snapshot(env)
        _, _, done, _, info = env.step(policy(env) if policy else rng.random(N_ACT))
        yield before, snapshot(env), info


def snapshot(env):
    x, y = env.positions()
    return {v: dict(i=i, x=x[i], y=y[i], hop=env.hop[i], s=env.s[i], vel=env.vel[i], host=env.host[i],
                    dest=env.route[i, env.rlen[i] - 1], rlen=env.rlen[i], travelled=env.hop[i] * BLOCK + env.s[i])
            for i, v in enumerate(env.vid)}


def test_gymnasium_api():
    check_env(GridEnv(), skip_render_check=True)
    obs, _ = GridEnv().reset(seed=0)
    assert obs.shape == (N_OBS,)


def test_same_seed_same_trajectory():
    runs = []
    for _ in range(2):
        env, rng = GridEnv(), np.random.default_rng(1)
        trace = [env.reset(seed=3)[0]]
        done = False
        while not done:
            obs, r, done, _, _ = env.step(rng.random(N_ACT))
            trace += [obs, r]
        runs.append(np.concatenate([np.ravel(x) for x in trace]))
    np.testing.assert_array_equal(*runs)


def test_evaluate_matches_step_and_does_not_step():
    env, rng = GridEnv(), np.random.default_rng(0)
    env.reset(seed=0)
    for _ in range(40):
        actions = rng.random((8, N_ACT))
        before = (env.s.copy(), env.host.copy(), env.backlog.copy(), env.vid.copy(), env.t)
        predicted = env.evaluate(actions)
        for x, y in zip(before, (env.s, env.host, env.backlog, env.vid, env.t)):
            np.testing.assert_array_equal(x, y)
        _, r, _, _, _ = env.step(actions[3])
        assert r == predicted[3]


def test_street_graph():
    st = STREETS
    for u in range(len(st.xy)):
        for w in st.succ[u]:
            d = st.xy[w] - st.xy[u]
            assert np.isclose(np.abs(d).sum(), BLOCK) and (d == 0).any()  # one block, along one axis
        assert len(st.succ[u]) <= 2  # one-way: straight on, or the one legal turn
    for u in range(len(st.xy)):
        for w in st.succ[u]:
            assert st.edge[w, u] == -1  # no street runs both ways
    for s in st.starts:  # every exit side can be reached from every start
        assert all(len(st.reachable[s, z]) for z in NEIGHBOURS)


@pytest.mark.parametrize("cap", [0, 3, 1])
def test_vehicles_obey_the_street_rules(cap):
    env = GridEnv(block_capacity=cap)
    st = env.st
    for seed in range(3):
        for before, after, info in episode(env, seed):
            blk = env.block()
            assert (blk >= 0).all() and ((0 <= env.s) & (env.s <= BLOCK)).all()  # on a legal block
            x, y = env.positions()
            assert in_map(x, y).all()
            if cap:
                assert np.bincount(blk, minlength=st.n_edges).max() <= cap
            assert (env.age <= env.cfg.max_trip_slots).all()
            for v, b in before.items():
                a = after.get(v)
                if a is None:
                    continue
                moved = a["travelled"] - b["travelled"]
                assert -1e-9 <= moved <= b["vel"] + 1e-9  # forward only, never faster than its speed
                if moved < b["vel"] - 1e-9:
                    assert cap and a["s"] == BLOCK  # held up only by a full block, and waiting at its end
                assert a["dest"] == b["dest"]  # the destination is fixed


def test_routes_are_shortest_and_end_at_a_gate_of_the_chosen_side():
    env = GridEnv(block_capacity=0, max_trip_slots=1000)
    st = env.st
    for before, after, _ in episode(env, 0):
        for i in range(len(env.vid)):
            r = env.route[i, :env.rlen[i]]
            assert (st.edge[r[:-1], r[1:]] >= 0).all()
            assert len(r) - 1 == st.dist[r[0], r[-1]]
            assert st.zone[r[0]] == A and r[-1] in st.gates[st.zone[r[-1]]]
        for v, b in before.items():  # a vehicle leaves only by reaching its destination
            if v not in after:
                assert b["travelled"] + b["vel"] >= (b["rlen"] - 1) * BLOCK - 1e-9


def test_exit_sides_follow_the_weights():
    env = GridEnv(block_capacity=0, exit_weights=(0.7, 0.1, 0.1, 0.1))
    sides = []
    for seed in range(4):
        env.reset(seed=seed)
        sides += list(env.st.zone[env.route[np.arange(len(env.vid)), env.rlen - 1]])
    share = np.bincount(sides, minlength=5)[1:] / len(sides)
    np.testing.assert_allclose(share, [0.7, 0.1, 0.1, 0.1], atol=0.06)


@pytest.mark.parametrize("route_aware", [True, False])
def test_predicted_exit_zone(route_aware):
    """With route information the predicted next zone is always right; from the heading alone it is not."""
    env = GridEnv(block_capacity=0, route_aware=route_aware)
    right = wrong = 0
    for seed in range(3):
        env.reset(seed=seed)
        done = False
        rng = np.random.default_rng(seed)
        while not done:
            p = env._prep()
            in_a = p["zone"] == A
            guess = {v: (p["pred"][i], p["tte"][i]) for i, v in enumerate(env.vid) if in_a[i]}
            _, _, done, _, _ = env.step(rng.random(N_ACT))
            x, y = env.positions()
            zone_now = dict(zip(env.vid, zone_of(x, y)))
            for v, (pred, tte) in guess.items():
                z = zone_now.get(v)
                if z is None or z == A:
                    if route_aware and z == A:
                        assert tte >= 1 - 1e-9  # predicted to stay in A for this slot at least
                    continue
                right += z == pred
                wrong += z != pred
                if route_aware:
                    assert tte < 1 + 1e-9
    assert right > 50
    assert (wrong == 0) if route_aware else (wrong > 0)


def test_migrations_go_where_the_action_says_and_only_there():
    env = GridEnv()
    rng = np.random.default_rng(0)
    env.reset(seed=4)
    n_checked = 0
    for t in range(40):
        a = np.concatenate([rng.random(15), rng.integers(0, 2, 12).astype(float)])  # each group all or nothing
        p = env._prep()
        host, vid = env.host.copy(), env.vid.copy()
        moved_to = {}
        for g, h in enumerate(GROUP_HOST):
            if a[15 + g] == 1:
                moved_to.update({vid[i]: h for i in p["cand"][g]})
                n_checked += len(p["cand"][g])
        forced = {vid[i]: p["zone"][i] for i in np.flatnonzero(p["forced"])}
        _, _, _, _, info = env.step(a)
        assert info["migrations"] == len(moved_to) + len(forced) and info["forced"] == len(forced)
        new = dict(zip(env.vid, env.host))
        for v, h0 in zip(vid, host):
            if v in new:
                expected = moved_to.get(v, forced.get(v, h0))
                assert new[v] == expected
    assert n_checked > 50


def test_candidates():
    env = GridEnv()
    for _ in episode(env, 1, policy=lambda e: np.concatenate([np.ones(15), np.full(12, 0.5)])):
        p = env._prep()
        for g, (d, k) in enumerate(zip(GROUP_HOST, GROUP_SERVICE)):
            idx = p["cand"][g]
            assert (env.host[idx] == A).all() and (env.svc[idx] == k).all() and (p["pred"][idx] == d).all()
            assert (np.diff(p["tte"][idx]) >= 0).all()  # most overdue first
            outside = p["zone"][idx] != A
            assert (p["zone"][idx][outside] == d).all() and (p["tte"][idx][outside] <= 0).all()
            assert (p["tte"][idx] < env.cfg.mig_window).all()


def test_every_migration_is_charged():
    """c_mig changes the reward by c_mig per migration (the agent's and the network rule's) and nothing else."""
    envs = [GridEnv(c_mig=0.0), GridEnv(c_mig=0.3)]
    rng, total_forced = np.random.default_rng(0), 0
    for e in envs:
        e.reset(seed=2)
    for t in range(40):
        a = rng.random(N_ACT)
        a[15:] = 1.0 if t % 3 else 0.0  # migrate early and often, so that some go to the wrong neighbour
        p = envs[0]._prep()
        n_mig = envs[0]._resolve(a)["n_mig"].sum() + p["n_forced"]
        total_forced += p["n_forced"]
        r0, r1 = (e.step(a)[1] for e in envs)
        assert r0 - r1 == pytest.approx(0.3 * n_mig)
    assert total_forced > 0


def test_reward_from_per_user_recomputation():
    """Recompute each vehicle's delay and utility with the capstone's functions and add them up."""
    env, rng = GridEnv(c_backlog=0.0, c_mig=0.0), np.random.default_rng(0)
    env.reset(seed=6)
    for _ in range(15):
        a = rng.random(N_ACT)
        a[15:] = 0.0
        p, res = env._prep(), env._resolve(a)
        brb_per_user = np.zeros((20, 3))  # recomputed: RSU split, then equal shares per user
        n_all = p["count"].sum(2)
        share = np.vstack([(a[:12].reshape(4, 3) / a[:12].reshape(4, 3).sum(1, keepdims=True)),
                           (n_all[4:] * [4, 6, 8]) / np.maximum((n_all[4:] * [4, 6, 8]).sum(1, keepdims=True), 1e-9)])
        for r in range(20):
            for k in range(3):
                if n_all[r, k]:
                    brb_per_user[r, k] = np.floor(share[r, k] * 50 + 1e-9) // n_all[r, k]
        users_a = p["count"][:, :, A].sum(0)
        crb = np.floor(a[12:15] / a[12:15].sum() * 100 + 1e-9)
        left = crb - np.minimum(env.backlog, crb)
        crb_a = np.where((users_a > 0) & (left >= users_a), left // np.maximum(users_a, 1), 0)
        total = 0.0
        for i in np.flatnonzero(~p["forced"]):
            r, k, h = p["rsu"][i], env.svc[i], env.host[i]
            brb, c = brb_per_user[r, k], (crb_a[k] if h == A else p["crb_user"][h, k])
            if brb == 0 or c == 0:
                continue
            svc = capstone.SERVICE_SET[k]
            d = capstone.service_delay(svc, brb, c) + env.cfg.backhaul * RSU_HOP[r, h]
            total += 1.0 if d < svc.thresh else 0.0 if d > svc.max_thresh else (svc.max_thresh - d) / (svc.max_thresh - svc.thresh)
        assert res["reward"][0] == pytest.approx(total, rel=1e-9, abs=1e-9)
        env.step(a)


def test_slot_maths_matches_the_corridor():
    for seed in range(4):
        env, rng = ClosedLoopEnv(arrival_rate=[3.5, 5, 7, 6.5][seed], c_backlog=0.05), np.random.default_rng(seed)
        env.reset(seed=seed)
        for t in range(40):
            acts = rng.random((16, 21))
            acts[:4, 18:] = 1.0
            p, c = env._prep(), env.cfg
            ours = slot.resolve(acts, count=p["count"], removed=p["removed"], n_cand=p["n_cand"], group_service=[0, 1, 2],
                                n_rsu_a=5, rsu_hop=np.stack([env.under_b, ~env.under_b], 1),
                                host_crb_user=np.stack([np.zeros(3), p["crb_b_user"]]), backlog=env.backlog,
                                crb_a=c.crb_a, q_max=c.q_max, backhaul=c.backhaul, c_mig=c.c_mig,
                                c_backlog=c.c_backlog, brb_weight=env.brb_weight)
            theirs = env._resolve(acts)
            for k in theirs:
                np.testing.assert_array_equal(ours[k], theirs[k])
            env.step(acts[t % 16])


def test_heuristics_and_oracle_on_the_grid():
    from mec.baselines import MIGRATION, SPLIT, SlotOracle, heuristic
    env = GridEnv()
    env.reset(seed=1)
    oracle = SlotOracle(iters=8, popsize=16)
    tied = SlotOracle("edge", iters=8, popsize=16)
    for _ in range(3):
        p = env._prep()
        for split in SPLIT:
            for rule, limit in (("never", -np.inf), ("late", 0.0), ("edge", 1.0), ("all", np.inf)):
                a = heuristic(split, rule)(env)
                assert a.shape == (N_ACT,) and (a >= 0).all() and np.isfinite(a).all()
                want = sum((p["tte"][idx] < limit).sum() for idx in p["cand"])
                assert env._resolve(a)["n_mig"].sum() == want
        best = max(env.evaluate(heuristic(s, m)(env))[0] for s in SPLIT for m in MIGRATION)
        assert env.evaluate(oracle(env))[0] >= best
        a = tied(env)
        np.testing.assert_array_equal(a[15:], MIGRATION["edge"](env))
        env.step(a)


def test_triage_split_is_the_best_crb_split_for_its_brb_split():
    from mec.baselines import heuristic
    env, rng = GridEnv(q_max=10_000), np.random.default_rng(0)
    env.reset(seed=3)
    for _ in range(25):
        a = heuristic("triage", "edge")(env)
        others = np.tile(a, (1500, 1))
        others[:, 12:15] = rng.dirichlet(np.ones(3), 1500)
        assert env.evaluate(a)[0] >= env.evaluate(others).max() - 1e-9
        env.step(a)


@pytest.mark.parametrize("gamma", [0.0, 0.98])
def test_td3_on_the_grid(gamma):
    import torch
    from mec.td3 import TD3
    env = GridEnv()
    agent = TD3(gamma=gamma, hidden=32, batch=16, seed=0, n_obs=N_OBS, n_act=N_ACT, n_split=env.n_split)
    obs, _ = env.reset(seed=0)
    for a in (agent.act(obs), agent.act(obs, explore=True), agent.random_action()):
        assert a.shape == (N_ACT,) and np.allclose(a[:15].reshape(5, 3).sum(1), 1, atol=1e-5)
        assert ((0 <= a[15:]) & (a[15:] <= 1)).all()
    for _ in range(40):
        a = agent.random_action()
        obs2, r, done, _, _ = env.step(a)
        agent.store(obs, a, r, done, obs2)
        obs = obs2
    before = [q.clone() for q in agent.actor.parameters()]
    for _ in range(4):
        agent.update()
    assert any(not torch.equal(b, q) for b, q in zip(before, agent.actor.parameters()))


# ---- hybrid control: RL migrates, the triage rule splits ----------------------------------------
@pytest.mark.parametrize("grid", [False, True])
def test_hybrid_wrapper_uses_the_rule_split(grid):
    from mec.baselines import heuristic, migration_rule
    from mec.hybrid import HybridEnv
    from mec.td3 import TD3
    make = (lambda: GridEnv()) if grid else (lambda: ClosedLoopEnv())
    hyb, ref = HybridEnv(make()), make()
    check_env(HybridEnv(make()), skip_render_check=True)
    n_mig = 12 if grid else 3
    assert hyb.action_space.shape == (n_mig,)
    hyb.reset(seed=5)
    ref.reset(seed=5)
    rule = migration_rule("edge")
    for _ in range(40):
        mig = rule(ref)  # the same migrations through both paths give the same slot
        _, r1, _, _, _ = hyb.step(mig)
        _, r2, _, _, _ = ref.step(heuristic("triage", "edge")(ref))
        assert r1 == r2
    agent = TD3(hidden=16, n_obs=hyb.observation_space.shape[0], n_act=n_mig, n_split=hyb.n_split)
    obs, _ = hyb.reset(seed=0)
    for a in (agent.act(obs), agent.act(obs, explore=True), agent.random_action()):
        assert a.shape == (n_mig,) and ((0 <= a) & (a <= 1)).all()


def test_threshold_migration_rules():
    from mec.baselines import MIGRATION, migration_rule
    env = GridEnv()
    env.reset(seed=2)
    for name, x in (("late", "w0"), ("edge", "w1")):
        np.testing.assert_array_equal(MIGRATION[name](env), migration_rule(x)(env))
    p = env._prep()
    assert migration_rule("w1.5")(env) @ p["n_cand"] >= migration_rule("w1")(env) @ p["n_cand"]


def test_group_observation_counts_the_candidates():
    plain, rich = GridEnv(), GridEnv(group_obs=True)
    assert rich.observation_space.shape == (N_OBS + 36,)
    rng = np.random.default_rng(0)
    o1, _ = plain.reset(seed=3)
    o2, _ = rich.reset(seed=3)
    for _ in range(40):
        np.testing.assert_array_equal(o1, o2[:N_OBS])  # the first 59 features are unchanged
        p = rich._prep()
        extra = np.rint(o2[N_OBS:] * 5).reshape(12, 3)
        np.testing.assert_array_equal(extra.sum(1), p["n_cand"])
        for g, idx in enumerate(p["cand"]):
            t = p["tte"][idx]
            np.testing.assert_array_equal(extra[g], [(t < 0).sum(), ((0 <= t) & (t < 1)).sum(), (t >= 1).sum()])
        a = rng.random(N_ACT)
        o1, o2 = plain.step(a)[0], rich.step(a)[0]


@pytest.mark.parametrize("grid", [False, True])
def test_threshold_action_reproduces_the_threshold_rules(grid):
    from mec.baselines import heuristic
    from mec.hybrid import HybridEnv
    make = (lambda: GridEnv(group_obs=True)) if grid else (lambda: ClosedLoopEnv())
    for a, rule in ((0.5, "w1"), (0.25, "w0"), (0.375, "w0.5"), (0.0, "w-1")):
        hyb, ref = HybridEnv(make(), "threshold"), make()
        hyb.reset(seed=4)
        ref.reset(seed=4)
        n = hyb.action_space.shape[0]
        for _ in range(40):
            _, r1, _, _, _ = hyb.step(np.full(n, a))
            _, r2, _, _, _ = ref.step(heuristic("triage", rule)(ref))
            assert r1 == r2

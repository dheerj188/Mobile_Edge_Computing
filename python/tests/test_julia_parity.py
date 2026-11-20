"""Regression tests against numbers produced by the original Julia code.

The fixtures are Julia checkpoints (DDPG actor after 21 episodes, DQN Q after 20) exported with
tools/export_julia_weights.jl; the expected values are what training.jl / testing.jl and
training_dqn.jl / testing_dqn.jl printed for them on noised_series_7.
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import train_ddpg
import train_dqn
from mec import checkpoint
from mec.buffer import ReplayBuffer
from mec.data import load_series, normalize, raw_state
from mec.ddpg import Agent
from mec.dqn import Model
from mec.env import N_ACTION, N_STATE, action_mapper, snapshot
from mec.metrics import EpisodeMetrics, ensemble_average
from mec.nets import mlp

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def series():
    return load_series("noised_series_7_train.json"), load_series("noised_series_7_test.json")


@pytest.fixture(scope="module")
def ddpg_agent():
    agent = Agent(mlp(N_STATE, 100, N_ACTION, nn.Sigmoid()), mlp(N_STATE + N_ACTION, 100, 1, nn.ReLU()),
                  0.01, 0.01, ReplayBuffer(1, N_STATE, N_ACTION), 120, gamma=0.98)
    checkpoint.load(agent.actor, FIX / "julia_actor_21.json")
    agent.training_mode = False
    return agent


@pytest.fixture(scope="module")
def dqn_model():
    model = Model(mlp(5, 100, 1, nn.ReLU()), 0.01, ReplayBuffer(1, 4, 1), 200)
    checkpoint.load(model.Q, FIX / "julia_dqn_20.json")
    model.training_mode = False
    return model


def test_ddpg_returns(series, ddpg_agent):
    train, test = series
    assert train_ddpg.evaluate(ddpg_agent, train, 50, 40) == pytest.approx(282.3433841724755, rel=1e-12)
    assert train_ddpg.evaluate(ddpg_agent, test, 50, 40) == pytest.approx(281.71441238368635, rel=1e-12)


def test_ddpg_metrics(series, ddpg_agent):
    _, test = series
    per_episode = []
    for ep in range(50):
        m = EpisodeMetrics(40, track_rsu=True)
        for t in range(40):
            st = raw_state(test, ep, t)
            with torch.no_grad():
                a = ddpg_agent.actor(torch.as_tensor(normalize(st))).numpy()
            users = snapshot(st, action_mapper(a))
            m.record(t, users, sum(u.mig_service for u in users))
        per_episode.append(m.means())
    info = ensemble_average(per_episode)
    np.testing.assert_allclose(info["service_dels"], [0.20209721126887856, 0.2644855239476952, 0.1785603029939972], rtol=1e-12)
    np.testing.assert_allclose(info["violations"], [5.6665, 10.7705, 2.136], rtol=1e-12)
    np.testing.assert_allclose(info["non_allocs"], [4.2075, 8.776, 0.216], rtol=1e-12)
    np.testing.assert_allclose(info["allocs"], [94.9595, 0.0, 54.2545], rtol=1e-12)
    np.testing.assert_allclose(info["migs"], 8.5575, rtol=1e-12)
    np.testing.assert_allclose(info["rsu_allocs"][2], [0.0, 19.69, 20.407], rtol=1e-12)


def test_dqn_returns(series, dqn_model):
    train, test = series
    assert train_dqn.evaluate(dqn_model, train) == pytest.approx(493.2632712163227, rel=1e-12)
    assert train_dqn.evaluate(dqn_model, test) == pytest.approx(495.68745262501477, rel=1e-12)

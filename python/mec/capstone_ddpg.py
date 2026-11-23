"""The capstone's DDPG (mec/ddpg.py, ported from Julia), with the TD3 interface, for the closed-loop environments.

Same networks and settings as the capstone: one hidden layer of 100 tanh units, a sigmoid actor whose outputs
the environment normalises into splits, a ReLU on the critic output, lr 0.01, tau 0.01, buffer 2,000,
batch 120, always-noised actions (Gaussian 0.075, clipped to [0.01, 1]), no reward scaling, and learning from
the first full batch on (train with warmup = 0).
"""
import numpy as np
import torch
from torch import nn

from .buffer import ReplayBuffer
from .ddpg import Agent
from .nets import mlp


class CapstoneDDPG:
    def __init__(self, gamma=0.98, seed=0, n_obs=43, n_act=21, n_split=18, anchor_weight=0.0, **_):
        assert anchor_weight == 0.0
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_act = n_act
        self.agent = Agent(mlp(n_obs, 100, n_act, nn.Sigmoid()), mlp(n_obs + n_act, 100, 1, nn.ReLU()), 0.01, 0.01,
                           ReplayBuffer(2000, n_obs, n_act), 120, gamma=gamma, tau=0.01, eps=1, rng=self.rng)

    def act(self, obs, explore=False):
        self.agent.training_mode = explore
        return np.asarray(self.agent.choose_action(np.asarray(obs, np.float32)), dtype=np.float32)

    def random_action(self):
        raise RuntimeError("the capstone DDPG has no random warm-up: train it with warmup = 0")

    def store(self, obs, action, reward, done, next_obs, anchor=None):
        self.agent.memory.store_transition(obs, action, reward, done, next_obs)
        self.agent.step_cnt += 1

    def update(self):
        if self.agent.step_cnt > self.agent.batch_size:
            self.agent.learn()

    @property
    def actor(self):
        return self.agent.actor

"""DQN with a target network (port of dqn.jl).

Reference: Mnih et al., "Playing Atari with Deep Reinforcement Learning", 2013.
The Q network takes [state; action] and outputs a single value.
"""
import copy

import numpy as np
import torch

from .buffer import ReplayBuffer
from .env_dqn import ACTION_SPACE
from .nets import hard_update


class Model:
    def __init__(self, Q, lr, memory: ReplayBuffer, batch_size, update_freq=10, gamma=0.98, eps=0.99,
                 rng=None):
        self.Q = Q
        self.Q_target = copy.deepcopy(Q)
        self.opt = torch.optim.Adam(Q.parameters(), lr=lr)
        self.memory = memory
        self.training_mode = True
        self.batch_size = batch_size
        self.step_cnt = 0
        self.update_freq = update_freq
        self.gamma = gamma
        self.eps = eps
        self.rng = rng if rng is not None else np.random.default_rng()

    def greedy(self, obs):
        """argmax over ACTION_SPACE for a batch of states (n, 4). Ties go to the first action (False)."""
        obs = torch.as_tensor(np.asarray(obs, dtype=np.float32)).reshape(-1, 4)
        n = obs.shape[0]
        with torch.no_grad():
            q = torch.cat([self.Q(torch.cat([obs, torch.full((n, 1), float(a))], 1)) for a in ACTION_SPACE], 1)
        return q.argmax(1).bool().numpy()

    def choose_action(self, obs):
        if self.training_mode and self.rng.random() < self.eps:
            return bool(self.rng.integers(len(ACTION_SPACE)))
        return bool(self.greedy(obs)[0])

    def learn(self):
        s, a, r, t, s_n = self.memory.sample(self.batch_size, self.rng)
        # NOTE: as in dqn.jl, the greedy next action is chosen from s (not s′).
        a_n = torch.as_tensor(self.greedy(s), dtype=torch.float32).unsqueeze(1)
        s, a, r, t, s_n = (torch.as_tensor(x) for x in (s, a, r, t, s_n))
        # Bootstrap target
        with torch.no_grad():
            y = r.unsqueeze(1) + self.gamma * (1 - t.float().unsqueeze(1)) * self.Q_target(torch.cat([s_n, a_n], 1))
        # Optimize the Q network using bootstrap target
        loss = ((y - self.Q(torch.cat([s, a], 1))) ** 2).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        # Update target network
        if (self.step_cnt - self.batch_size) % self.update_freq == 0:
            hard_update(self.Q_target, self.Q)

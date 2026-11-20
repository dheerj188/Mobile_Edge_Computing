"""DDPG algorithm definition (port of ddpg.jl)."""
import copy

import numpy as np
import torch

from .buffer import ReplayBuffer
from .nets import soft_update


class Agent:
    def __init__(self, actor, critic, actor_lr, critic_lr, memory: ReplayBuffer, batch_size,
                 gamma=0.99, tau=0.01, eps=0.99, rng=None):
        self.actor = actor
        self.critic = critic
        self.target_actor = copy.deepcopy(actor)
        self.target_critic = copy.deepcopy(critic)
        # Flux's Adam(η) defaults match torch's: β=(0.9, 0.999), ϵ=1e-8
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(critic.parameters(), lr=critic_lr)
        self.memory = memory
        self.training_mode = True
        self.batch_size = batch_size
        self.step_cnt = 0
        self.gamma = gamma
        self.tau = tau
        self.eps = eps
        self.rng = rng if rng is not None else np.random.default_rng()

    def choose_action(self, obs):
        """Return the actor output as a float32 array, or a float64 noised action in training."""
        with torch.no_grad():
            action = self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        if self.training_mode:
            delta, big_delta = 0.01, 0.075
            noised_action = np.clip(action + big_delta * self.rng.standard_normal(len(action)), delta, 1)
            # epsilon greedy method for selecting actions
            return action if self.rng.random() > self.eps else noised_action
        return action

    def learn(self):
        s, a, r, t, s_n = (torch.as_tensor(x) for x in self.memory.sample(self.batch_size, self.rng))
        r = r.unsqueeze(1)
        t = t.float().unsqueeze(1)
        # Bootstrap target
        with torch.no_grad():
            y = r + self.gamma * (1 - t) * self.target_critic(torch.cat([s_n, self.target_actor(s_n)], 1))
        # Optimize the critic network using bootstrap target
        critic_loss = ((y - self.critic(torch.cat([s, a], 1))) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        # Optimize the actor network by maximizing value (minimizing -value)
        actor_loss = -self.critic(torch.cat([s, self.actor(s)], 1)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()  # only the actor's params step; critic grads are cleared before use
        # Update target networks by using polyak averaging
        soft_update(self.target_actor, self.actor, self.tau)
        soft_update(self.target_critic, self.critic, self.tau)

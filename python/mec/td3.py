"""TD3 (Fujimoto et al., 2018) for the closed-loop environments (corridor by default; pass the sizes for the grid).

The actor ends in one softmax per split and a sigmoid per migration fraction, so its output is a valid
action. Exploration and target-smoothing noise are added to the logits, which keeps noisy actions valid
too. gamma = 0 gives the myopic learner of the proposal: the critic then regresses the slot reward.
"""
import copy

import numpy as np
import torch
from torch import nn

from .closed_loop import N_ACT, N_OBS
from .env import N_SERVICE

N_SPLIT = N_ACT - N_SERVICE  # logits that go through a softmax, in groups of N_SERVICE


def mlp(n_in, n_out, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))


class Actor(nn.Module):
    def __init__(self, hidden, n_obs=N_OBS, n_act=N_ACT, n_split=N_SPLIT):
        super().__init__()
        self.n_split = n_split
        self.net = mlp(n_obs, n_act, hidden)

    def to_action(self, z):
        """Logits -> action: a softmax per split, a sigmoid per migration fraction."""
        split = torch.softmax(z[:, :self.n_split].reshape(len(z), -1, N_SERVICE), -1).reshape(len(z), -1)
        return torch.cat([split, torch.sigmoid(z[:, self.n_split:])], 1)

    def forward(self, obs, noise=0.0):
        return self.to_action(self.net(obs) + noise)


class TD3:
    def __init__(self, gamma=0.98, hidden=256, lr=3e-4, tau=0.005, batch=256, buffer=200_000, explore=0.5,
                 smooth=0.2, smooth_clip=0.5, delay=2, reward_scale=0.05, seed=0, n_obs=N_OBS, n_act=N_ACT,
                 n_split=N_SPLIT):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_act = n_act
        self.actor = Actor(hidden, n_obs, n_act, n_split)
        self.critics = nn.ModuleList([mlp(n_obs + n_act, 1, hidden) for _ in range(2)])
        self.actor_t, self.critics_t = copy.deepcopy(self.actor), copy.deepcopy(self.critics)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=lr)
        self.gamma, self.tau, self.batch, self.delay = gamma, tau, batch, delay
        self.explore, self.smooth, self.smooth_clip, self.reward_scale = explore, smooth, smooth_clip, reward_scale
        # replay memory: obs, action, reward, done, next obs
        self.mem = [np.zeros((buffer, n), dtype=np.float32) for n in (n_obs, n_act, 1, 1, n_obs)]
        self.n_stored, self.n_updates = 0, 0

    @torch.no_grad()
    def act(self, obs, explore=False):
        noise = torch.as_tensor(self.rng.standard_normal(self.n_act) * self.explore, dtype=torch.float32) if explore else 0.0
        return self.actor(torch.as_tensor(obs).unsqueeze(0), noise)[0].numpy()

    def random_action(self):
        """Logits drawn from N(0, 1): used to fill the buffer before learning starts."""
        return self.actor.to_action(torch.as_tensor(self.rng.standard_normal((1, self.n_act)), dtype=torch.float32))[0].numpy()

    def store(self, obs, action, reward, done, next_obs):
        i = self.n_stored % len(self.mem[0])
        for m, x in zip(self.mem, (obs, action, reward * self.reward_scale, float(done), next_obs)):
            m[i] = x
        self.n_stored += 1

    def update(self):
        idx = self.rng.integers(min(self.n_stored, len(self.mem[0])), size=self.batch)
        s, a, r, d, s2 = (torch.as_tensor(m[idx]) for m in self.mem)
        with torch.no_grad():
            target = r
            if self.gamma > 0:
                noise = (torch.randn(self.batch, self.n_act) * self.smooth).clamp(-self.smooth_clip, self.smooth_clip)
                sa2 = torch.cat([s2, self.actor_t(s2, noise)], 1)
                target = r + self.gamma * (1 - d) * torch.min(*(q(sa2) for q in self.critics_t))
        sa = torch.cat([s, a], 1)
        critic_loss = sum(((q(sa) - target) ** 2).mean() for q in self.critics)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self.n_updates += 1
        if self.n_updates % self.delay == 0:
            actor_loss = -self.critics[0](torch.cat([s, self.actor(s)], 1)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            with torch.no_grad():
                for net, net_t in ((self.actor, self.actor_t), (self.critics, self.critics_t)):
                    for p, p_t in zip(net.parameters(), net_t.parameters()):
                        p_t.mul_(1 - self.tau).add_(self.tau * p)

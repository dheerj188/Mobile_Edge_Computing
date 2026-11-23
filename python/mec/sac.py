"""SAC (Haarnoja et al., 2018) for the closed-loop environments.

The policy is a diagonal Gaussian over the unconstrained outputs z (logits); the environment action is
to_action(z): a softmax per split and a sigmoid per migration value, as for TD3. Treating that squash as part of
the environment keeps log-probabilities exact (no Jacobian correction needed): the critic is Q(s, z). The
entropy temperature is tuned to a target of -dim(z). gamma = 0 gives the myopic learner (target = r).
"""
import copy

import numpy as np
import torch
from torch import nn

from .env import N_SERVICE
from .td3 import mlp


class SAC:
    def __init__(self, gamma=0.98, hidden=256, lr=3e-4, tau=0.005, batch=256, buffer=200_000, reward_scale=0.05,
                 seed=0, n_obs=43, n_act=21, n_split=18, anchor_weight=0.0):
        assert anchor_weight == 0.0, "anchoring is implemented for TD3 only"
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_act, self.n_split = n_act, n_split
        self.policy = mlp(n_obs, 2 * n_act, hidden)  # mean and log std of z
        self.critics = nn.ModuleList([mlp(n_obs + n_act, 1, hidden) for _ in range(2)])
        self.critics_t = copy.deepcopy(self.critics)
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.target_entropy = -float(n_act)
        self.pi_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(self.critics.parameters(), lr=lr)
        self.a_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.gamma, self.tau, self.batch, self.reward_scale = gamma, tau, batch, reward_scale
        self.mem = [np.zeros((buffer, n), dtype=np.float32) for n in (n_obs, n_act, 1, 1, n_obs)]
        self.n_stored, self._last_z = 0, None

    def to_action(self, z):
        z = torch.as_tensor(z, dtype=torch.float32).reshape(-1, self.n_act)
        split = torch.softmax(z[:, :self.n_split].reshape(len(z), -1, N_SERVICE), -1).reshape(len(z), -1)
        return torch.cat([split, torch.sigmoid(z[:, self.n_split:])], 1)

    def _dist(self, s):
        mean, log_std = self.policy(s).chunk(2, -1)
        return torch.distributions.Normal(mean, log_std.clamp(-5, 2).exp())

    @torch.no_grad()
    def act(self, obs, explore=False):
        d = self._dist(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        z = d.sample() if explore else d.mean
        self._last_z = z[0].numpy()
        return self.to_action(z)[0].numpy()

    def random_action(self):
        z = self.rng.standard_normal(self.n_act).astype(np.float32)
        self._last_z = z
        return self.to_action(z)[0].numpy()

    def store(self, obs, action, reward, done, next_obs, anchor=None):
        """Stores the logits z of the last act() / random_action() call, not the squashed action."""
        i = self.n_stored % len(self.mem[0])
        for m, x in zip(self.mem, (obs, self._last_z, reward * self.reward_scale, float(done), next_obs)):
            m[i] = x
        self.n_stored += 1

    def update(self):
        idx = self.rng.integers(min(self.n_stored, len(self.mem[0])), size=self.batch)
        s, z, r, d, s2 = (torch.as_tensor(m[idx]) for m in self.mem)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            target = r
            if self.gamma > 0:
                d2 = self._dist(s2)
                z2 = d2.sample()
                logp2 = d2.log_prob(z2).sum(-1, keepdim=True)
                q2 = torch.min(*(q(torch.cat([s2, z2], 1)) for q in self.critics_t))
                target = r + self.gamma * (1 - d) * (q2 - alpha * logp2)
        q_loss = sum(((q(torch.cat([s, z], 1)) - target) ** 2).mean() for q in self.critics)
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        dist = self._dist(s)
        z_new = dist.rsample()
        logp = dist.log_prob(z_new).sum(-1, keepdim=True)
        q_new = torch.min(*(q(torch.cat([s, z_new], 1)) for q in self.critics))
        pi_loss = (alpha * logp - q_new).mean()
        self.pi_opt.zero_grad()
        pi_loss.backward()
        self.pi_opt.step()

        a_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.a_opt.zero_grad()
        a_loss.backward()
        self.a_opt.step()
        with torch.no_grad():
            for p, p_t in zip(self.critics.parameters(), self.critics_t.parameters()):
                p_t.mul_(1 - self.tau).add_(self.tau * p)

    # the evaluation and checkpoint code expects `.actor`
    @property
    def actor(self):
        return self.policy

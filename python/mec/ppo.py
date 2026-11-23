"""PPO (Schulman et al., 2017) with Dirichlet heads, as in the proposal.

Each split (a BRB split per RSU, the CRB split) is drawn from its own Dirichlet distribution, so it is a valid
simplex by construction; each migration value is drawn from a Beta distribution on [0, 1]. Evaluation uses the
distributions' means. On-policy: the agent collects `rollout` steps, then runs `epochs` passes of clipped
surrogate updates over minibatches, with GAE(lambda). gamma = 0 gives the myopic learner (advantage = r - V(s)).

The class has the same interface as TD3 (act / store / update), so train_td3.train runs it with warmup = 0:
update() is called every step and learns only when a rollout is complete.
"""
import numpy as np
import torch
from torch import nn

from .env import N_SERVICE
from .td3 import mlp


class PPO:
    def __init__(self, gamma=0.98, hidden=256, lr=3e-4, rollout=2048, epochs=10, minibatch=256, clip=0.2,
                 lam=0.95, value_coef=0.5, entropy_coef=0.001, max_grad=0.5, reward_scale=0.05, seed=0,
                 n_obs=43, n_act=21, n_split=18, anchor_weight=0.0):
        assert anchor_weight == 0.0, "anchoring is implemented for TD3 only"
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_act, self.n_split, self.n_mig = n_act, n_split, n_act - n_split
        # outputs: one concentration per split coordinate, two Beta parameters per migration value
        self.policy = mlp(n_obs, n_split + 2 * self.n_mig, hidden)
        self.value = mlp(n_obs, 1, hidden)
        self.opt = torch.optim.Adam(list(self.policy.parameters()) + list(self.value.parameters()), lr=lr)
        self.gamma, self.lam, self.clip, self.epochs, self.minibatch = gamma, lam, clip, epochs, minibatch
        self.value_coef, self.entropy_coef, self.max_grad, self.reward_scale = value_coef, entropy_coef, max_grad, reward_scale
        self.rollout = rollout
        self.buf = []
        self._last = None

    def _dists(self, s):
        out = nn.functional.softplus(self.policy(s)) + 1e-3
        dirichlets = [torch.distributions.Dirichlet(c) for c in out[:, :self.n_split].split(N_SERVICE, -1)] \
            if self.n_split else []
        ab = out[:, self.n_split:].reshape(len(s), self.n_mig, 2)
        return dirichlets, torch.distributions.Beta(ab[..., 0] + 1.0, ab[..., 1] + 1.0)

    @staticmethod
    def _interior(parts, n_dirichlet):
        """Keep samples strictly inside the support: each split clamped away from 0 and renormalised (so it
        stays on the simplex), each Beta value clamped away from 0 and 1."""
        out = []
        for i, x in enumerate(parts):
            if i < n_dirichlet:
                x = x.clamp(min=1e-6)
                x = x / x.sum(-1, keepdim=True)
            else:
                x = x.clamp(1e-6, 1 - 1e-6)
            out.append(x)
        return out

    def _log_prob(self, dists, a):
        dirichlets, beta = dists
        lp = sum(d.log_prob(a[:, i * N_SERVICE:(i + 1) * N_SERVICE]) for i, d in enumerate(dirichlets))
        lp = lp + beta.log_prob(a[:, self.n_split:]).sum(-1)
        ent = sum(d.entropy() for d in dirichlets) + beta.entropy().sum(-1)
        return lp, ent

    @torch.no_grad()
    def act(self, obs, explore=False):
        s = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        dirichlets, beta = self._dists(s)
        if explore:
            parts = [d.sample() for d in dirichlets] + [beta.sample()]
        else:
            parts = [d.mean for d in dirichlets] + [beta.mean]
        a = torch.cat(self._interior(parts, len(dirichlets)), -1)
        if explore:
            lp, _ = self._log_prob((dirichlets, beta), a)
            self._last = (float(lp), float(self.value(s)))
        return a[0].numpy()

    def random_action(self):
        raise RuntimeError("PPO is on-policy: train it with warmup = 0")

    def store(self, obs, action, reward, done, next_obs, anchor=None):
        logp, v = self._last
        self.buf.append((np.asarray(obs, np.float32), np.asarray(action, np.float32), reward * self.reward_scale,
                         float(done), np.asarray(next_obs, np.float32), logp, v))

    def update(self):
        if len(self.buf) < self.rollout:
            return
        s, a, r, d, s2, logp_old, v_old = (np.array(x) for x in zip(*self.buf))
        self.buf = []
        s, a, s2 = (torch.as_tensor(x) for x in (s, a, s2))
        with torch.no_grad():
            v_next = self.value(s2).squeeze(-1).numpy()
        # GAE over the stored order; an episode end (done) cuts the bootstrap
        adv = np.zeros(len(r), dtype=np.float32)
        last = 0.0
        for t in range(len(r) - 1, -1, -1):
            nonterminal = 1.0 - d[t]
            delta = r[t] + self.gamma * v_next[t] * nonterminal - v_old[t]
            last = delta + self.gamma * self.lam * nonterminal * last
            adv[t] = last
        ret = torch.as_tensor(adv + v_old, dtype=torch.float32)
        adv = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8))
        logp_old = torch.as_tensor(logp_old, dtype=torch.float32)
        n = len(r)
        for _ in range(self.epochs):
            for idx in np.array_split(self.rng.permutation(n), max(1, n // self.minibatch)):
                lp, ent = self._log_prob(self._dists(s[idx]), a[idx])
                ratio = (lp - logp_old[idx]).exp()
                pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[idx]).mean()
                v_loss = ((self.value(s[idx]).squeeze(-1) - ret[idx]) ** 2).mean()
                loss = pg + self.value_coef * v_loss - self.entropy_coef * ent.mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.policy.parameters()) + list(self.value.parameters()), self.max_grad)
                self.opt.step()

    @property
    def actor(self):
        return self.policy

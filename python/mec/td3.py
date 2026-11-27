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
                 n_split=N_SPLIT, anchor_weight=0.0, n_critics=2, freeze_actor=0):
        """anchor_weight > 0 keeps the actor near a reference policy, whose actions are passed to store():
        actor loss = -lam * Q + |pi(s) - a_ref(s)|^2 with lam = anchor_weight / mean|Q|, as in TD3+BC
        (Fujimoto and Gu, 2021). A larger anchor_weight trusts the critic more.
        n_critics=1, delay=1, smooth=0 gives DDPG (Lillicrap et al., 2016) with the same networks.
        freeze_actor: number of critic updates before the actor starts learning (for a warm-started actor)."""
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.n_act, self.freeze_actor = n_act, freeze_actor
        self.actor = Actor(hidden, n_obs, n_act, n_split)
        self.critics = nn.ModuleList([mlp(n_obs + n_act, 1, hidden) for _ in range(n_critics)])
        self.actor_t, self.critics_t = copy.deepcopy(self.actor), copy.deepcopy(self.critics)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=lr)
        self.gamma, self.tau, self.batch, self.delay = gamma, tau, batch, delay
        self.explore, self.smooth, self.smooth_clip, self.reward_scale = explore, smooth, smooth_clip, reward_scale
        # replay memory: obs, action, reward, done, next obs
        self.mem = [np.zeros((buffer, n), dtype=np.float32) for n in (n_obs, n_act, 1, 1, n_obs)]
        self.anchor_weight = anchor_weight
        self.anchor_mem = np.zeros((buffer, n_act), dtype=np.float32) if anchor_weight > 0 else None
        self.n_stored, self.n_updates = 0, 0

    @torch.no_grad()
    def act(self, obs, explore=False):
        noise = torch.as_tensor(self.rng.standard_normal(self.n_act) * self.explore, dtype=torch.float32) if explore else 0.0
        return self.actor(torch.as_tensor(obs).unsqueeze(0), noise)[0].numpy()

    def random_action(self):
        """Logits drawn from N(0, 1): used to fill the buffer before learning starts."""
        return self.actor.to_action(torch.as_tensor(self.rng.standard_normal((1, self.n_act)), dtype=torch.float32))[0].numpy()

    def store(self, obs, action, reward, done, next_obs, anchor=None):
        i = self.n_stored % len(self.mem[0])
        for m, x in zip(self.mem, (obs, action, reward * self.reward_scale, float(done), next_obs)):
            m[i] = x
        if self.anchor_mem is not None:
            self.anchor_mem[i] = anchor
        self.n_stored += 1

    def bc_pretrain(self, steps=1000, lr=1e-3):
        """Fit the actor to the reference actions in the buffer (behaviour cloning), then sync its target."""
        opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        n = min(self.n_stored, len(self.mem[0]))
        for _ in range(steps):
            idx = self.rng.integers(n, size=self.batch)
            s, a_ref = torch.as_tensor(self.mem[0][idx]), torch.as_tensor(self.anchor_mem[idx])
            loss = ((self.actor(s) - a_ref) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.actor_t.load_state_dict(self.actor.state_dict())
        return float(loss)

    def update(self):
        idx = self.rng.integers(min(self.n_stored, len(self.mem[0])), size=self.batch)
        s, a, r, d, s2 = (torch.as_tensor(m[idx]) for m in self.mem)
        with torch.no_grad():
            target = r
            if self.gamma > 0:
                noise = (torch.randn(self.batch, self.n_act) * self.smooth).clamp(-self.smooth_clip, self.smooth_clip)
                sa2 = torch.cat([s2, self.actor_t(s2, noise)], 1)
                # element-wise minimum over the critics (torch.min of a single tensor would reduce over the batch)
                target = r + self.gamma * (1 - d) * torch.stack([q(sa2) for q in self.critics_t]).min(0).values
        sa = torch.cat([s, a], 1)
        critic_loss = sum(((q(sa) - target) ** 2).mean() for q in self.critics)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self.n_updates += 1
        if self.n_updates % self.delay == 0 and self.n_updates <= self.freeze_actor:
            self._soft_update()
        elif self.n_updates % self.delay == 0:
            if self.anchor_mem is None:
                actor_loss = -self.critics[0](torch.cat([s, self.actor(s)], 1)).mean()
            else:
                pi = self.actor(s)
                q = self.critics[0](torch.cat([s, pi], 1))
                lam = self.anchor_weight / q.abs().mean().detach().clamp(min=1e-6)
                actor_loss = -lam * q.mean() + ((pi - torch.as_tensor(self.anchor_mem[idx])) ** 2).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            self._soft_update()

    def _soft_update(self):
        with torch.no_grad():
            for net, net_t in ((self.actor, self.actor_t), (self.critics, self.critics_t)):
                for p, p_t in zip(net.parameters(), net_t.parameters()):
                    p_t.mul_(1 - self.tau).add_(self.tau * p)

    def warm_start_residual(self, hybrid_actor_state):
        """Start a residual-control actor (corrections, then migrations) from a trained hybrid actor: the
        migration outputs copy the hybrid's, the correction logits start at exactly 0 (corrections 0.5), so the
        untrained residual policy is the hybrid policy."""
        net, n_mig = self.actor.net, hybrid_actor_state["net.4.bias"].shape[0]
        with torch.no_grad():
            for i in (0, 2):
                net[i].weight.copy_(hybrid_actor_state[f"net.{i}.weight"])
                net[i].bias.copy_(hybrid_actor_state[f"net.{i}.bias"])
            net[4].weight.zero_(), net[4].bias.zero_()
            net[4].weight[-n_mig:] = hybrid_actor_state["net.4.weight"]
            net[4].bias[-n_mig:] = hybrid_actor_state["net.4.bias"]
        self.actor_t.load_state_dict(self.actor.state_dict())

"""Potential-based reward shaping with a potential written as code (by an LLM).

    r'(s, a, s') = r(s, a, s') + gamma * Phi(s') - Phi(s),   with Phi(terminal) = 0

Ng, Harada and Russell (ICML 1999) show that adding a term of this form leaves the optimal policy unchanged,
so shaping can change how fast and how well an agent learns, never what it should learn. The discounted
shaped return of any episode is the true return minus Phi(s_0) (tested).

Phi sees `state_view(obs)`, the same dict as written policies, i.e. only what the agent observes. Its value is
clipped to [-bound, bound] (default 1000: a full episode's return is about 1250). Only the training environment is shaped; evaluation always uses the true reward.
"""
import math

import gymnasium as gym

from .llm_policy import PolicyError, load_function, state_view


class ShapedEnv(gym.Wrapper):
    def __init__(self, env, code, grid, gamma=0.98, bound=1000.0):
        super().__init__(env)
        self.n_split = env.n_split
        self.fn, self.grid, self.gamma, self.bound = load_function(code, "potential"), grid, gamma, bound

    def potential(self, obs):
        v = self.fn(state_view(obs, self.grid))
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise PolicyError(f"potential must return a number, got {type(v).__name__}") from None
        if not math.isfinite(v):
            raise PolicyError("potential returned a non-finite value")
        return max(-self.bound, min(self.bound, v))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.phi = self.potential(obs)
        return obs, info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        phi_next = 0.0 if terminated else self.potential(obs)
        shaping = self.gamma * phi_next - self.phi
        self.phi = phi_next
        return obs, r + shaping, terminated, truncated, dict(info, true_reward=r, shaping=shaping)

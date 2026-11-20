"""Hybrid control: the agent decides only the migrations; a fixed rule decides the resource splits.

    env = HybridEnv(ClosedLoopEnv(c_mig=0.5))                    # 3 actions (one per service)
    env = HybridEnv(GridEnv(c_mig=0.5, group_obs=True), "threshold")  # 12 (one per direction and service)

Each slot, the migration decisions come from the agent and the BRB and CRB splits from `split` (default
"triage": BRBs by users x data size, CRBs by exhaustive search given those migrations). The rule-based
policies `triage:<migration rule>` use exactly the same splits, so any difference between them and an
agent on this wrapper comes from the migration decisions alone.

Two ways to read the agent's action a_g in [0, 1] for migration group g:
  "fraction"   migrate round(a_g x candidates) of the group, most overdue first.
  "threshold"  migrate the candidates less than theta_g slots from the edge, with
               theta_g = THETA_LO + a_g (THETA_HI - THETA_LO). a_g = 0.5 gives theta = 1, the `edge` rule
               (`w1`), so a constant output reproduces every `triage:w<x>` rule with x in [-1, 3], and
               an untrained agent starts close to `triage:w1`.
"""
import gymnasium as gym
import numpy as np

from .baselines import SPLIT

THETA_LO, THETA_HI = -1.0, 3.0


def theta_of(a):
    return THETA_LO + np.clip(a, 0.0, 1.0) * (THETA_HI - THETA_LO)


class HybridEnv(gym.Wrapper):
    n_split = 0  # the agent outputs no split, only migration decisions

    def __init__(self, env, mig_action="fraction", split="triage"):
        super().__init__(env)
        assert mig_action in ("fraction", "threshold")
        self.mig_action = mig_action
        self.split = SPLIT[split]
        n_mig = env.action_space.shape[0] - env.n_split
        self.action_space = gym.spaces.Box(0.0, 1.0, (n_mig,), np.float32)

    def fractions(self, a):
        a = np.clip(np.asarray(a, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if self.mig_action == "fraction":
            return a
        p = self.env.unwrapped._prep()
        theta = theta_of(a)
        return np.array([(p["tte"][idx] < th).sum() / max(len(idx), 1) for idx, th in zip(p["cand"], theta)])

    def full_action(self, a):
        mig = self.fractions(a)
        return np.concatenate([self.split(self.env.unwrapped, mig), mig])

    def step(self, a):
        return self.env.step(self.full_action(a))

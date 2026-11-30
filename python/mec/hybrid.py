"""Hybrid control: the agent decides only the migrations; a fixed rule decides the resource splits.

    env = HybridEnv(ClosedLoopEnv(c_mig=0.5))                    # 3 actions (one per service)
    env = HybridEnv(GridEnv(c_mig=0.5, group_obs=True), "threshold")  # 12 (one per direction and service)

Each slot, the migration decisions come from the agent and the BRB and CRB splits from `split` (default
"triage": BRBs by users x data size, CRBs by exhaustive search given those migrations; "oracle": the per-slot
oracle's splits given those migrations, about 40 ms per slot). The rule-based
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
from .env import N_SERVICE

THETA_LO, THETA_HI = -1.0, 3.0


def theta_of(a):
    return THETA_LO + np.clip(a, 0.0, 1.0) * (THETA_HI - THETA_LO)


def oracle_split(env, mig):
    """The per-slot oracle's BRB and CRB splits given the migrations (CMA-ES on the true simulator, as `oracle:late`)."""
    from .baselines import SlotOracle  # local: baselines imports nothing from here, but keep the module light
    oracle = SlotOracle(None)
    oracle.migration = lambda e: mig
    return oracle(env)[:env.n_split]


class HybridEnv(gym.Wrapper):
    n_split = 0  # the agent outputs no split, only migration decisions

    def __init__(self, env, mig_action="fraction", split="triage"):
        super().__init__(env)
        assert mig_action in ("fraction", "threshold")
        self.mig_action = mig_action
        self.split = oracle_split if split == "oracle" else SPLIT[split]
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


class ResidualEnv(HybridEnv):
    """Residual control: the agent corrects the triage split and decides the migrations (as "fraction").

    Action: n_split corrections c in [0, 1] followed by one migration fraction per group. With r the triage
    split, share i of split group j gets weight max((r_i + FLOOR) e^(SCALE (2 c_i - 1)) - FLOOR, 0), and the
    weights are normalised per group. A correction of 0.5 gives exactly the triage split (HybridEnv), so an
    untrained agent (sigmoid outputs near 0.5) starts near the hybrid policy; a share the rule sets to 0 can
    still grow (up to FLOOR (e^SCALE - 1) before normalising), and a share can at most shrink to 0.
    """
    FLOOR, SCALE = 0.02, 2.0

    def __init__(self, env, split="triage"):
        super().__init__(env, "fraction", split)
        self.n_corr = env.n_split
        self.action_space = gym.spaces.Box(0.0, 1.0, (env.action_space.shape[0],), np.float32)

    def full_action(self, a):
        a = np.clip(np.asarray(a, dtype=np.float64).reshape(-1), 0.0, 1.0)
        corr, mig = a[:self.n_corr], a[self.n_corr:]
        base = self.split(self.env.unwrapped, mig)
        return np.concatenate([self.correct(base, corr), mig])

    def correct(self, base, corr):
        b = base.reshape(-1, N_SERVICE)
        w = np.maximum((b + self.FLOOR) * np.exp(self.SCALE * (2 * corr.reshape(b.shape) - 1)) - self.FLOOR, 0.0)
        tot = w.sum(1, keepdims=True)
        return np.where(tot > 0, w / np.where(tot > 0, tot, 1), b).ravel()

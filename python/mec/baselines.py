"""Baselines for the closed-loop environments: heuristics and the per-slot oracle (proposal, Section 5.3).

A policy is a callable `policy(env) -> action`. Baselines read the simulator state directly. They work on
the corridor (ClosedLoopEnv) and the grid (GridEnv): both expose `n_rsu_a`, `n_split`, `group_service`,
`backhaul_a`, `nominal_upload` and the same `_prep()` fields (count, cand, removed, n_cand, tte).
"""
import cma
import numpy as np

from .closed_loop import A, DATA_BITS, WORK, best_levels
from .env import N_SERVICE


# ---- allocation rules: 18 values (BRB split per RSU, CRB split), given the migration fractions ---
def _after_migration(env, mig):
    """Vehicles per RSU and service (all, and those hosted on A) once the migrating instances are down."""
    p = env._prep()
    n_mig = np.floor(mig * p["n_cand"] + 0.5).astype(int)
    gone = np.zeros(p["count"].shape[:2])
    for g, k in enumerate(env.group_service):
        gone[:, k] += p["removed"][g][n_mig[g]]
    return p["count"].sum(2) - gone, p["count"][:, :, A] - gone


def uniform_split(env, mig):
    return np.full(env.n_split, 1 / N_SERVICE)


def proportional_split(env, mig):
    """The capstone heuristic: BRBs by vehicle count; CRBs by (instances on A) x compute need."""
    n_all, n_a = _after_migration(env, mig)
    return np.concatenate([n_all[:env.n_rsu_a].ravel(), n_a.sum(0) * WORK])  # the environment normalises each split


def triage_split(env, mig):
    """BRBs by vehicle count x data size (equal upload times); CRBs by exhaustive search for this slot.

    The CRB split is the best one for the current slot given those BRBs and migrations (as long as the
    backlog buffer is not full), so this is a myopic rule.
    """
    c = env.cfg
    n_all, n_a = _after_migration(env, mig)
    users = n_a.sum(0)
    level = best_levels(n_a, env.nominal_upload(n_all) + env.backhaul_a[:, None], c.crb_a, env.backlog, c.c_backlog)
    crb = np.where(level > 0, env.backlog + level * users, 0.0)
    # Spare CRBs clear the queues of the services that are not served, one service after the other.
    queued = np.where(level > 0, 0.0, env.backlog + users)
    crb += np.minimum(queued, np.maximum(c.crb_a - crb.sum() - (np.cumsum(queued) - queued), 0))
    crb[np.argmax(level)] += c.crb_a - crb.sum()  # anything left changes nothing; the split must sum to 1
    brb = n_all[:env.n_rsu_a] * DATA_BITS
    return np.concatenate([np.where(brb.sum(1, keepdims=True) > 0, brb, 1.0).ravel(), crb])


# ---- migration rules: a fraction of the candidates per service ----------------------------------
def migrate_within(slots):
    """Migrate an instance once its vehicle is less than `slots` slots from the edge of A's coverage.

    slots=1 is the proposal's rule (the vehicle is under B's RSUs in the next slot), 0 migrates only
    after the vehicle has crossed, -inf never migrates, inf migrates every candidate.
    """
    def rule(env):
        p = env._prep()
        return np.array([(p["tte"][idx] < slots).sum() / max(len(idx), 1) for idx in p["cand"]])
    return rule


MIGRATION = {"never": migrate_within(-np.inf), "late": migrate_within(0.0), "edge": migrate_within(1.0),
             "all": migrate_within(np.inf)}
SPLIT = {"uniform": uniform_split, "proportional": proportional_split, "triage": triage_split}


def migration_rule(name):
    """A named rule (never / late / edge / all), or `w<x>`: migrate once less than x slots from the edge."""
    return MIGRATION[name] if name in MIGRATION else migrate_within(float(name[1:]))


def heuristic(split, migration):
    split, migration = SPLIT[split], migration_rule(migration)

    def policy(env):
        mig = migration(env)
        return np.concatenate([split(env, mig), mig])
    return policy


# ---- per-slot oracle ----------------------------------------------------------------------------
def _decode(z, n_split, mig=None):
    """Unconstrained search variables -> actions: a softmax per split, a sigmoid per migration fraction."""
    z = np.atleast_2d(z)
    logits = z[:, :n_split].reshape(len(z), -1, N_SERVICE)
    e = np.exp(logits - logits.max(-1, keepdims=True))
    split = (e / e.sum(-1, keepdims=True)).reshape(len(z), -1)
    m = 1 / (1 + np.exp(-z[:, n_split:])) if mig is None else np.broadcast_to(mig, (len(z), len(mig)))
    return np.concatenate([split, m], 1)


class SlotOracle:
    """Maximise the reward of the current slot with CMA-ES on the true simulator: the best myopic policy.

    migration: None lets the search choose the migrations too (fully myopic). A rule name fixes them,
               and the search only chooses the splits (myopic allocation, rule-based migration).
    backlog_price: the search charges this much per queued task instead of c_backlog (None = c_backlog).
               A price above c_backlog stands for the future cost of a queue, i.e. it is not myopic.
    """

    def __init__(self, migration=None, backlog_price=None, popsize=48, iters=40, sigma=1.5, seed=0):
        self.migration = migration_rule(migration) if migration else None
        self.backlog_price = backlog_price
        self.popsize, self.iters, self.sigma = popsize, iters, sigma
        self.rng = np.random.default_rng(seed)

    def objective(self, env, actions):
        res = env._resolve(actions)
        extra = 0.0 if self.backlog_price is None else (self.backlog_price - env.cfg.c_backlog) * res["backlog"].sum(1)
        return res["reward"] - extra

    def __call__(self, env):
        mig = self.migration(env) if self.migration else None
        # Candidates that the search must at least match: every heuristic.
        seeds = np.array([np.concatenate([s(env, m), m]) for s in SPLIT.values()
                          for m in ([r(env) for r in MIGRATION.values()] if mig is None else [mig])])
        best_a, best_f = None, -np.inf

        def consider(actions):
            nonlocal best_a, best_f
            f = self.objective(env, actions)
            i = int(np.argmax(f))
            if f[i] > best_f:
                best_a, best_f = actions[i].copy(), f[i]
            return f

        consider(seeds)
        ns = env.n_split
        x0 = np.zeros(env.action_space.shape[0] if mig is None else ns)
        x0[:ns] = np.log(np.clip(best_a[:ns], 1e-3, None))
        if mig is None:
            x0[ns:] = np.clip(np.log((best_a[ns:] + 1e-3) / (1 - best_a[ns:] + 1e-3)), -4, 4)
        es = cma.CMAEvolutionStrategy(x0, self.sigma, dict(popsize=self.popsize, verbose=-9, tolflatfitness=np.inf,
                                                           seed=int(self.rng.integers(1, 2**31))))
        for _ in range(self.iters):
            z = es.ask()
            es.tell(z, list(-consider(_decode(np.array(z), ns, mig))))
        return best_a


def run_episode(env, policy, seed, gamma=0.98):
    """One episode. Returns the discounted return and per-slot averages of the info fields."""
    env.reset(seed=seed)
    g, done, t, log = 0.0, False, 0, []
    while not done:
        _, r, done, _, info = env.step(policy(env))
        g += gamma ** t * r
        t += 1
        log.append(info)
    out = {k: float(np.mean([i[k] for i in log])) for k in log[0]}
    out["return"] = g
    return out

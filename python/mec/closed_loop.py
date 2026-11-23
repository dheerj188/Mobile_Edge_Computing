"""Closed-loop vehicular edge environment: the sequential MDP of the CSCE 642 proposal (Section 4.3).

Geometry
    A one-way road of 10 km. Server A, which the agent controls, covers RSUs 1-5 (0-5 km). Server B,
    the next server, covers RSUs 6-10 (5-10 km) and is run by a fixed rule (`Config.b_rule`). Vehicles
    enter in the first km, drive right and leave at 10 km.

What makes it sequential
    * Placement. Every vehicle's service instance lives on one server ("host"). It stays there until
      the agent migrates it A -> B. A vehicle served by the server of the other zone pays `backhaul`
      seconds of extra delay, and an instance left on A keeps using A's CRBs after the vehicle has
      driven into B's zone.
    * Migration. It takes the slot in which it is ordered (the vehicle gets no service in that slot),
      costs `c_mig`, and from the next slot on the instance uses B's CRBs.
    * Backlog. A task that gets no CRB is queued per service. Queued tasks are cleared first, one CRB
      each, before the current users of that service get compute: q' = max(0, q + users - CRBs).

The radio and compute model, the services and the utility are the capstone's (mec.env). With no
backlog, no migrations and nobody hosted on B, the reward equals mec.env.reward (see the tests).

The reward of a slot is a deterministic function of the simulator state and the action, so
`evaluate` can score any number of candidate actions without stepping (used by the per-slot oracle).
"""
import itertools
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from .constants import transmit_rate
from .env import B_BAR, C_BAR, N_RSU, N_SERVICE, RSU_R, SERVICE_SET, SLOT_DUR

RSU_LEN = 2 * RSU_R  # km of road covered by one RSU
ZONE_LEN = RSU_LEN * N_RSU  # km of road covered by one server
RATE_PER_BRB = transmit_rate(200, 1)  # bit/s of one BRB (the capstone fixes the distance at 200 m)
DATA_BITS = np.array([s.data_size * 1e6 for s in SERVICE_SET])
WORK = np.array([s.crb_needed for s in SERVICE_SET])
TAU, TAU_MAX = SERVICE_SET[0].thresh, SERVICE_SET[0].max_thresh

N_BRB_ACT = N_RSU * N_SERVICE  # 15: a BRB split over services for each RSU of A
N_ACT = N_BRB_ACT + 2 * N_SERVICE  # + CRB split (3) + migration fraction per service (3) = 21
N_OBS = 2 * N_RSU * N_SERVICE + 2 * N_SERVICE + N_SERVICE + 2 + 1 + 1  # 43
A, B = 0, 1  # host ids
EPS = 1e-9  # guards the floors against shares like 0.3 * 50 = 14.999999999999998
LEVELS = np.array(list(itertools.product(range(11), repeat=N_SERVICE)))  # CRBs per user, per service


@dataclass
class Config:
    # Mean number of new vehicles per slot (Poisson). 5 gives about 31 vehicles per server, the load
    # of the capstone's noised_series_7 benchmark (30.6); 3.5 and 6.5 match its series 5 and 9.
    arrival_rate: float = 5.0
    n_slots: int = 40
    c_mig: float = 0.2  # c_m: cost of one migration
    c_backlog: float = 0.02  # c_q: cost of one queued task per slot
    backhaul: float = 0.1  # seconds added when a vehicle is served by the other zone's server
    mig_window: float = 2.0  # an instance can be migrated once its vehicle is this many slots from the edge
    q_max: int = 60  # backlog buffer per service; overflow is dropped
    crb_a: int = C_BAR
    crb_b: int = C_BAR
    # How B allocates. "triage": BRBs by users x data size, CRBs by exhaustive search (best_levels).
    # "proportional": the capstone heuristic, BRBs by users and CRBs by users x compute need.
    b_rule: str = "triage"
    # B's own load in CRBs, exogenous: an AR(1) process around bg_mean, clipped to [0, bg_max]
    bg_mean: float = 20.0
    bg_std: float = 6.0
    bg_rho: float = 0.8
    bg_max: float = 50.0
    # vehicle speed in km/h: Normal(mean, std) truncated to [lo, hi], as in the capstone
    speed_mean: float = 32.0
    speed_std: float = 4.0
    speed_lo: float = 24.0
    speed_hi: float = 40.0


def _simplex(x):
    """Project non-negative weights onto the simplex along the last axis (uniform if all are zero)."""
    x = np.clip(x, 0.0, None)
    s = x.sum(-1, keepdims=True)
    return np.where(s > 0, x / np.where(s > 0, s, 1.0), 1.0 / x.shape[-1])


def user_utility(delay):
    return np.clip((TAU_MAX - delay) / (TAU_MAX - TAU), 0.0, 1.0)


def brb_per_user(n, weight):
    """BRBs per user when every RSU splits its B_BAR blocks in proportion to `weight` (n: RSU x service)."""
    share = weight / np.maximum(weight.sum(-1, keepdims=True), EPS)
    return np.where(n > 0, np.floor(share * B_BAR + EPS) // np.maximum(n, 1), 0)


def best_levels(n, delay_before_compute, capacity, backlog=0.0, c_backlog=0.0):
    """CRBs per user of each service that maximise this slot's utility on one server. Exact.

    n[r, k] users have the given delay before compute. Serving service k at u >= 1 CRBs per user costs
    its backlog plus u per user. At u = 0 its users are queued; spare CRBs clear queued tasks, and what
    stays queued is charged c_backlog per task (the buffer limit q_max is ignored here).
    """
    users = n.sum(0)
    cost = np.where(LEVELS > 0, backlog + LEVELS * users, 0).sum(1)
    queued = np.where(LEVELS > 0, 0, backlog + users).sum(1)
    with np.errstate(divide="ignore"):
        delay = delay_before_compute + (WORK / LEVELS)[:, None, :]
    value = (n * user_utility(delay)).sum((1, 2)) - c_backlog * np.maximum(queued - (capacity - cost), 0)
    return LEVELS[np.argmax(np.where(cost <= capacity + EPS, value, -np.inf))]


def service_delays(n, delay, down):
    """Mean delay per service. n, delay: (RSU, service, host); down: users per service whose instance is down.
    As in the capstone's metrics, a user with no resources (or down) counts as TAU_MAX."""
    d = np.where(np.isfinite(delay), delay, TAU_MAX)
    total = (n * d).sum((0, 2)) + down * TAU_MAX
    users = n.sum((0, 2)) + down
    return {f"delay_{k + 1}": float(total[k] / users[k]) if users[k] > 0 else 0.0 for k in range(N_SERVICE)}


class ClosedLoopEnv(gym.Env):
    """Action: 21 values in [0, 1] = 5 BRB splits (3 each), 1 CRB split (3), 3 migration fractions.

    The splits are renormalised to sum to 1. A migration fraction m_k moves round(m_k * n) of the n
    candidate instances of service k, the ones closest to leaving A's coverage first.
    """

    metadata = {"render_modes": []}

    # what the baselines and the TD3 agent need to know about the action layout (shared with GridEnv)
    n_rsu_a = N_RSU
    n_split = N_BRB_ACT + N_SERVICE
    group_service = np.arange(N_SERVICE)  # one migration group per service, all towards B

    def __init__(self, cfg=None, **overrides):
        self.cfg = cfg if cfg is not None else Config(**overrides)
        self.observation_space = gym.spaces.Box(0.0, np.inf, (N_OBS,), np.float32)
        self.action_space = gym.spaces.Box(0.0, 1.0, (N_ACT,), np.float32)
        self.under_b = np.arange(2 * N_RSU) >= N_RSU  # RSUs of server B
        self.backhaul_a = self.cfg.backhaul * self.under_b  # extra delay of an A-hosted user, per RSU
        self.brb_weight = DATA_BITS if self.cfg.b_rule == "triage" else np.ones(N_SERVICE)
        self._cache = None

    def nominal_upload(self, n):
        """Upload time per RSU and service if every RSU split its BRBs by users x data size."""
        with np.errstate(divide="ignore"):
            return DATA_BITS / (brb_per_user(n, n * DATA_BITS) * RATE_PER_BRB)

    # ---- mobility -------------------------------------------------------------------------------
    def _spawn(self, n):
        rng, c = self.np_random, self.cfg
        speed = np.empty(n)
        todo = np.ones(n, dtype=bool)
        while todo.any():  # rejection sampling of the truncated normal
            speed[todo] = rng.normal(c.speed_mean, c.speed_std, todo.sum())
            todo = (speed < c.speed_lo) | (speed > c.speed_hi)
        pos = rng.choice(np.arange(0, 1.125, 0.125), n)  # as in the capstone's gen_vehs
        return pos, speed * SLOT_DUR / 60, rng.integers(N_SERVICE, size=n)

    def _move(self):
        """Advance every vehicle by one slot, drop those past B's coverage and add the arrivals."""
        self.pos = self.pos + self.vel
        keep = self.pos < 2 * ZONE_LEN
        pos, vel, svc = self._spawn(self.np_random.poisson(self.cfg.arrival_rate))
        self.pos = np.concatenate([self.pos[keep], pos])
        self.vel = np.concatenate([self.vel[keep], vel])
        self.svc = np.concatenate([self.svc[keep], svc])
        self.host = np.concatenate([self.host[keep], np.full(len(pos), A)])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = self.cfg
        self.pos, self.vel = np.empty(0), np.empty(0)
        self.svc, self.host = np.empty(0, dtype=int), np.empty(0, dtype=int)
        for _ in range(int(np.ceil(2 * ZONE_LEN / (c.speed_lo * SLOT_DUR / 60))) + 1):  # fill the road
            self._move()
        self.host = (self.pos >= ZONE_LEN).astype(int)  # start with every instance in its own zone
        self.backlog = np.zeros(N_SERVICE)
        self.bg = float(np.clip(self.np_random.normal(c.bg_mean, c.bg_std), 0, c.bg_max))
        self.t = 0
        self._cache = None
        return self._obs(), {}

    # ---- one slot -------------------------------------------------------------------------------
    def slots_to_edge(self):
        """Slots until each vehicle leaves A's coverage (negative once it has)."""
        return (ZONE_LEN - self.pos) / self.vel

    def _prep(self):
        """Everything about the current slot that does not depend on the action."""
        if self._cache is not None:
            return self._cache
        c = self.cfg
        rsu = np.minimum((self.pos // RSU_LEN).astype(int), 2 * N_RSU - 1)
        count = np.zeros((2 * N_RSU, N_SERVICE, 2))
        np.add.at(count, (rsu, self.svc, self.host), 1)
        # Migration candidates per service, the ones closest to leaving first.
        tte = self.slots_to_edge()
        cand, removed = [], []
        for k in range(N_SERVICE):
            idx = np.flatnonzero((self.host == A) & (self.svc == k) & (tte < c.mig_window))
            idx = idx[np.argsort(tte[idx], kind="stable")]
            cum = np.zeros((len(idx) + 1, 2 * N_RSU))  # cum[n, r]: how many of the first n are under RSU r
            cum[np.arange(1, len(idx) + 1), rsu[idx]] = 1
            cand.append(idx)
            removed.append(cum.cumsum(0))
        # Server B decides its CRBs per user at the start of the slot, from the vehicles it sees.
        n_b, free = count[:, :, B], c.crb_b - self.bg
        if c.b_rule == "triage":
            upload = self.nominal_upload(count.sum(2))
            crb_b_user = best_levels(n_b, upload + (c.backhaul * ~self.under_b)[:, None], free)
        else:
            need = n_b.sum(0) * WORK
            crb_b = np.floor(free * need / max(need.sum(), EPS) + EPS)
            crb_b_user = np.where(n_b.sum(0) > 0, crb_b // np.maximum(n_b.sum(0), 1), 0)
        self._cache = dict(count=count, tte=tte, cand=cand, removed=removed, crb_b_user=crb_b_user,
                           n_cand=np.array([len(i) for i in cand]))
        return self._cache

    def _resolve(self, actions):
        """Allocations, delays and reward of the current slot for a batch of actions (P x 21)."""
        c, p = self.cfg, self._prep()
        a = np.asarray(actions, dtype=np.float64).reshape(-1, N_ACT)
        n_act = len(a)
        brb_share = _simplex(a[:, :N_BRB_ACT].reshape(n_act, N_RSU, N_SERVICE))
        crb_share = _simplex(a[:, N_BRB_ACT:N_BRB_ACT + N_SERVICE])
        mig_frac = np.clip(a[:, N_BRB_ACT + N_SERVICE:], 0.0, 1.0)

        # Migrating instances are down for this slot: they use no BRBs and no CRBs.
        n_mig = np.floor(mig_frac * p["n_cand"] + 0.5).astype(int)
        n_a = np.stack([p["count"][:, k, A] - p["removed"][k][n_mig[:, k]] for k in range(N_SERVICE)], -1)
        n_b = p["count"][:, :, B]
        n_all = n_a + n_b  # active users per RSU and service

        # BRBs: the agent's split under A's RSUs, B's rule under B's RSUs.
        brb_user = np.concatenate([brb_per_user(n_all[:, :N_RSU], brb_share),
                                   brb_per_user(n_all[:, N_RSU:], n_all[:, N_RSU:] * self.brb_weight)], 1)

        # CRBs of A: queued tasks first (one CRB each), the rest shared equally by the current users.
        users_a = n_a.sum(1)
        crb = np.floor(crb_share * c.crb_a + EPS)
        left = crb - np.minimum(self.backlog, crb)
        crb_a_user = np.where((users_a > 0) & (left >= users_a), left // np.maximum(users_a, 1), 0)
        backlog = np.clip(self.backlog + users_a - crb, 0, c.q_max)

        with np.errstate(divide="ignore"):
            upload = DATA_BITS / (brb_user * RATE_PER_BRB)
            delay_a = upload + (WORK / crb_a_user)[:, None, :] + (c.backhaul * self.under_b)[:, None]
            delay_b = upload + WORK / p["crb_b_user"] + (c.backhaul * ~self.under_b)[:, None]
        delay = np.stack([delay_a, delay_b], -1)  # (P, RSU, service, host); inf = nothing allocated
        n = np.stack([n_a, np.broadcast_to(n_b, n_a.shape)], -1)
        utility = user_utility(delay)
        reward = (n * utility).sum((1, 2, 3)) - c.c_mig * n_mig.sum(1) - c.c_backlog * backlog.sum(1)
        return dict(reward=reward, n_mig=n_mig, backlog=backlog, n=n, delay=delay, utility=utility)

    def evaluate(self, actions):
        """Reward that each action (one per row) would get in the current slot. Does not step."""
        return self._resolve(actions)["reward"]

    def step(self, action):
        c, p = self.cfg, self._prep()
        res = self._resolve(action)
        n_mig = res["n_mig"][0]
        n, delay = res["n"][0], res["delay"][0]
        n_users = len(self.pos)
        remote = n[N_RSU:, :, A].sum() + n[:N_RSU, :, B].sum()
        info = dict(
            users=n_users, migrations=int(n_mig.sum()), remote=int(remote),
            utility=float((n * res["utility"][0]).sum()),
            violations=float((n * (delay > TAU_MAX)).sum() + n_mig.sum()),  # too late, not allocated or down
            backlog=float(res["backlog"][0].sum()),
            **service_delays(n, delay, n_mig.astype(float)),
        )
        for k in range(N_SERVICE):
            self.host[p["cand"][k][:n_mig[k]]] = B
        self.backlog = res["backlog"][0]
        self._move()
        self.bg = float(np.clip(c.bg_mean + c.bg_rho * (self.bg - c.bg_mean) + self.np_random.normal(0, c.bg_std),
                                0, c.bg_max))
        self.t += 1
        self._cache = None
        # The horizon is part of the task and the time is in the observation, so the end is terminal.
        return self._obs(), float(res["reward"][0]), self.t >= c.n_slots, False, info

    # ---- observation ----------------------------------------------------------------------------
    def _obs(self):
        """43 features, each divided by a fixed typical size (not L2-normalised: that hides the load)."""
        c, p = self.cfg, self._prep()
        tte = p["tte"][self.host == A]
        return np.concatenate([
            p["count"].sum(2).ravel() / 5,  # vehicles per RSU and service, A's zone then B's (30)
            p["count"].sum(0).T.ravel() / 15,  # instances hosted on A, then on B, per service (6)
            self.backlog / 15,  # queued tasks per service (3)
            [(tte < 1).sum() / 10, (tte < 2).sum() / 10],  # A's instances leaving within 1 / 2 slots (2)
            [(c.crb_b - self.bg) / C_BAR],  # CRBs of B that are free for our vehicles (1)
            [self.t / c.n_slots],  # time (1)
        ]).astype(np.float32)

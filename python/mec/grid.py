"""2D street-grid version of the closed-loop environment.

Geometry
    Five 5 km x 5 km zones in a plus: the agent's server A in the middle, neighbours N, E, S and W around
    it (the corners are not part of the map). Each zone has 2 x 2 RSU cells of 2.5 km. Streets run every
    1.25 km at (i + 0.5) x 1.25 km, so a zone edge is always crossed in the middle of a block.

Movement (the constraints)
    * One-way streets that alternate direction: even horizontal streets run east, odd ones west; even
      vertical streets run north, odd ones south. A vehicle drives on one block at a time, turns only at
      intersections and never reverses.
    * Fixed destinations. A trip starts at a random intersection of A, with its instance on A. Its exit
      side is drawn from `exit_weights`, then an exit gate on that side: an intersection of that
      neighbour from which a street leaves the map. The vehicle follows one shortest route there (drawn
      at random among the shortest ones when the trip starts) and leaves when it arrives.
    * Road capacity. A block holds at most `block_capacity` vehicles (0 = no limit). A vehicle that
      reaches the end of its block waits at the intersection while its next block is full. Vehicles
      further along their block move first. A trip whose first block is full does not start.
    * Speeds are the capstone's (24-40 km/h), so a vehicle passes at most one intersection per slot.
    * A trip older than `max_trip_slots` is removed (also the guard against gridlock).

Servers
    A vehicle uses the RSU it is under and the CRBs of the server that hosts its instance. Each zone hop
    between them adds `backhaul` seconds (A to a neighbour is 1 hop, neighbour to neighbour is 2).
    A is run by the agent, as in the corridor. Each neighbour splits BRBs by users x data size and CRBs
    by exhaustive search (`best_levels`), out of what its own background load (an AR(1) process around
    `bg_mean`, one value per neighbour) leaves free.

Migration
    The agent decides only A's outbound migrations: a fraction per (direction, service) group. The
    candidates of group (d, k) are A's instances of service k whose vehicle is already in d's zone, or
    is in A and expected to cross into d within `mig_window` slots; the most overdue move first.
    "Expected" uses the vehicle's heading (as if it drove straight on) unless `route_aware` is set, in
    which case it uses the vehicle's actual route.
    Network rule: an instance on a neighbour whose vehicle is now in a third zone (a migration to the
    wrong neighbour) follows the vehicle; it is down for that slot and costs `c_mig`, like any migration.
    An instance on a neighbour whose vehicle drove back into A stays where it is and pays the backhaul.

The reward and the observation follow the corridor (see the README). Only vehicles whose trip starts in
A are simulated: a neighbour's own traffic is its background load, and capacity counts our vehicles only.
"""
from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from . import slot
from .closed_loop import DATA_BITS, RATE_PER_BRB, TAU_MAX, best_levels, brb_per_user, service_delays
from .env import C_BAR, N_SERVICE, SLOT_DUR

ZONE_LEN = 5.0  # km
CELL = 2.5  # km, side of an RSU cell
BLOCK = 1.25  # km between two intersections
A, N, E, S, W = range(5)
ZONE_NAMES = "ANESW"
NEIGHBOURS = (N, E, S, W)
N_HOST = 5
ORIGIN = np.array([[0, 0], [0, 5], [5, 0], [0, -5], [-5, 0]], dtype=float)  # lower-left corner of each zone
HEADING = np.array([[0, 0], [0, 1], [1, 0], [0, -1], [-1, 0]])  # a heading is named by the zone it points to
N_RSU_ZONE = 4
N_RSU_ALL = N_HOST * N_RSU_ZONE
HOPS = np.array([[0 if z == h else 1 if A in (z, h) else 2 for h in range(N_HOST)] for z in range(N_HOST)])
RSU_ZONE = np.repeat(np.arange(N_HOST), N_RSU_ZONE)
RSU_HOP = HOPS[RSU_ZONE]  # (RSU, host)
GROUP_HOST = np.repeat(NEIGHBOURS, N_SERVICE)  # migration groups, direction-major: N1 N2 N3 E1 ... W3
GROUP_SERVICE = np.tile(np.arange(N_SERVICE), len(NEIGHBOURS))
N_GROUP = len(GROUP_HOST)
N_SPLIT = N_RSU_ZONE * N_SERVICE + N_SERVICE  # 15
N_ACT = N_SPLIT + N_GROUP  # 27
N_OBS = 12 + 12 + 15 + 3 + 12 + 4 + 1  # 59


@dataclass
class GridConfig:
    # Mean number of new trips per slot (Poisson). Calibrated so that about 31 vehicles are under A,
    # the load of the corridor and of the capstone's noised_series_7 benchmark.
    arrival_rate: float = 6.0
    n_slots: int = 40
    c_mig: float = 0.2
    c_backlog: float = 0.02
    backhaul: float = 0.1  # seconds per zone hop
    mig_window: float = 2.0
    q_max: int = 60
    crb_a: int = C_BAR
    crb_n: int = C_BAR  # CRBs of each neighbour
    route_aware: bool = False
    # Add, per migration group (direction x service), A's candidates already across / crossing within 1 slot /
    # within 1-2 slots (36 features). Off by default so that earlier runs reproduce; the hybrid needs it.
    group_obs: bool = False
    exit_weights: tuple = (0.25, 0.25, 0.25, 0.25)  # N, E, S, W
    block_capacity: int = 3  # of our vehicles per block (they stand for all traffic); 0 = no limit
    max_trip_slots: int = 30
    warmup_slots: int = 30
    # Each neighbour's own load in CRBs: AR(1) around bg_mean (N, E, S, W), clipped to [0, bg_max].
    bg_mean: tuple = (70.0, 70.0, 70.0, 70.0)  # leaves each neighbour as many CRBs per instance as A
    bg_std: float = 6.0
    bg_rho: float = 0.8
    bg_max: float = 95.0
    speed_mean: float = 32.0
    speed_std: float = 4.0
    speed_lo: float = 24.0
    speed_hi: float = 40.0


def zone_of(x, y):
    z = np.full(np.shape(x), A)
    z = np.where(y >= ZONE_LEN, N, z)
    z = np.where(x >= ZONE_LEN, E, z)
    z = np.where(y < 0, S, z)
    return np.where(x < 0, W, z)


def in_map(x, y):
    return ((0 <= x) & (x < ZONE_LEN) & (-ZONE_LEN <= y) & (y < 2 * ZONE_LEN)) | \
           ((0 <= y) & (y < ZONE_LEN) & (-ZONE_LEN <= x) & (x < 2 * ZONE_LEN))


def rsu_of(x, y, zone):
    cx = np.clip(((x - ORIGIN[zone, 0]) // CELL).astype(int), 0, 1)
    cy = np.clip(((y - ORIGIN[zone, 1]) // CELL).astype(int), 0, 1)
    return zone * N_RSU_ZONE + cx * 2 + cy


class Streets:
    """The one-way street graph, shortest distances and exit gates. Built once."""

    def __init__(self):
        coord = -ZONE_LEN + (np.arange(12) + 0.5) * BLOCK
        ij = [(i, j) for i in range(12) for j in range(12) if in_map(coord[i], coord[j])]
        index = {p: v for v, p in enumerate(ij)}
        self.xy = np.array([(coord[i], coord[j]) for i, j in ij])
        self.zone = zone_of(self.xy[:, 0], self.xy[:, 1])
        n = len(ij)
        self.succ, gate = [[] for _ in range(n)], np.zeros(n, dtype=bool)
        for v, (i, j) in enumerate(ij):
            for di, dj in ((1 if j % 2 == 0 else -1, 0), (0, 1 if i % 2 == 0 else -1)):
                w = index.get((i + di, j + dj))
                if w is None:
                    gate[v] = True  # this street leaves the map here
                else:
                    self.succ[v].append(w)
        self.edge = np.full((n, n), -1)
        edges = [(u, w) for u in range(n) for w in self.succ[u]]
        for e, (u, w) in enumerate(edges):
            self.edge[u, w] = e
        self.edge_from = np.array([u for u, _ in edges])
        self.edge_to = np.array([w for _, w in edges])
        d = self.xy[self.edge_to] - self.xy[self.edge_from]
        self.edge_heading = np.select([d[:, 1] > 0, d[:, 0] > 0, d[:, 1] < 0], [N, E, S], W)
        self.n_edges = len(edges)
        # all-pairs shortest distances in blocks (BFS from every node)
        self.dist = np.full((n, n), 10 ** 6)
        for src in range(n):
            self.dist[src, src], todo = 0, deque([src])
            while todo:
                u = todo.popleft()
                for w in self.succ[u]:
                    if self.dist[src, w] > self.dist[src, u] + 1:
                        self.dist[src, w] = self.dist[src, u] + 1
                        todo.append(w)
        self.starts = np.flatnonzero(self.zone == A)
        self.gates = {z: np.flatnonzero(gate & (self.zone == z)) for z in NEIGHBOURS}
        # reachable[s, z]: gates on side z that can be reached from start s
        self.reachable = {(s, z): self.gates[z][self.dist[s, self.gates[z]] < 10 ** 6]
                          for s in self.starts for z in NEIGHBOURS}
        self.max_route = 1 + max(self.dist[s, g].max() for (s, z), g in self.reachable.items() if len(g))

    def route(self, start, dest, rng):
        """One shortest route, drawn uniformly at each intersection among the next nodes that keep it shortest."""
        path = [start]
        while path[-1] != dest:
            u = path[-1]
            nxt = [w for w in self.succ[u] if self.dist[w, dest] == self.dist[u, dest] - 1]
            path.append(nxt[rng.integers(len(nxt))] if len(nxt) > 1 else nxt[0])
        return path


STREETS = Streets()


class GridEnv(gym.Env):
    """Action: 27 values in [0, 1] = BRB split for A's 4 RSUs (4 x 3), CRB split (3), and a migration
    fraction per (direction, service) group (4 x 3, directions N E S W). Splits are renormalised."""

    metadata = {"render_modes": []}

    # what the baselines and the TD3 agent need to know about the action layout
    n_rsu_a = N_RSU_ZONE
    n_split = N_SPLIT
    group_service = GROUP_SERVICE

    def __init__(self, cfg=None, **overrides):
        self.cfg = cfg if cfg is not None else GridConfig(**overrides)
        c = self.cfg
        assert len(c.exit_weights) == 4 and len(c.bg_mean) == 4
        self.observation_space = gym.spaces.Box(0.0, np.inf, (N_OBS + (3 * N_GROUP if c.group_obs else 0),), np.float32)
        self.action_space = gym.spaces.Box(0.0, 1.0, (N_ACT,), np.float32)
        self.backhaul_a = c.backhaul * RSU_HOP[:, A]  # extra delay of an A-hosted user, per RSU
        self.st = STREETS
        self._cache = None

    @staticmethod
    def nominal_upload(n):
        """Upload time per RSU and service if every RSU split its BRBs by users x data size."""
        with np.errstate(divide="ignore"):
            return DATA_BITS / (brb_per_user(n, n * DATA_BITS) * RATE_PER_BRB)

    # ---- vehicles -------------------------------------------------------------------------------
    _FIELDS = ("vid", "route", "rzone", "next_exit", "rlen", "hop", "s", "vel", "svc", "host", "age")

    def _empty(self):
        m = self.st.max_route
        self.vid, self.rlen, self.hop, self.svc, self.host, self.age = (np.empty(0, dtype=int) for _ in range(6))
        self.s, self.vel = np.empty(0), np.empty(0)
        self.route, self.rzone, self.next_exit = (np.empty((0, m), dtype=int) for _ in range(3))

    def _keep(self, mask):
        for f in self._FIELDS:
            setattr(self, f, getattr(self, f)[mask])

    def block(self):
        """Edge id of each vehicle's current block."""
        i = np.arange(len(self.s))
        return self.st.edge[self.route[i, self.hop], self.route[i, self.hop + 1]]

    def positions(self):
        i = np.arange(len(self.s))
        u, w = self.route[i, self.hop], self.route[i, self.hop + 1]
        xy = self.st.xy[u] + (self.st.xy[w] - self.st.xy[u]) * (self.s / BLOCK)[:, None]
        return xy[:, 0], xy[:, 1]

    def _spawn(self, n, occ):
        """Start up to n trips. Returns how many could not start because their first block was full."""
        rng, c, st = self.np_random, self.cfg, self.st
        speed = np.empty(n)
        todo = np.ones(n, dtype=bool)
        while todo.any():  # rejection sampling of the truncated normal
            speed[todo] = rng.normal(c.speed_mean, c.speed_std, todo.sum())
            todo = (speed < c.speed_lo) | (speed > c.speed_hi)
        svc = rng.integers(N_SERVICE, size=n)
        weights = np.asarray(c.exit_weights, dtype=float)
        rows, failed = [], 0
        for i in range(n):
            start = st.starts[rng.integers(len(st.starts))]
            ok = np.array([len(st.reachable[start, z]) > 0 for z in NEIGHBOURS])
            side = NEIGHBOURS[rng.choice(4, p=weights * ok / (weights * ok).sum())]
            gates = st.reachable[start, side]
            path = st.route(start, gates[rng.integers(len(gates))], rng)
            first = st.edge[path[0], path[1]]
            if c.block_capacity and occ[first] >= c.block_capacity:
                failed += 1
                continue
            occ[first] += 1
            rows.append((path, speed[i] * SLOT_DUR / 60, svc[i]))
        if rows:
            m = st.max_route
            route = np.full((len(rows), m), -1)
            next_exit = np.full((len(rows), m), -1)
            for r, (path, _, _) in enumerate(rows):
                route[r, :len(path)] = path
                z = st.zone[path]
                nxt = -1
                for b in range(len(path) - 2, -1, -1):  # first block at or after b that leaves A
                    if z[b] == A and z[b + 1] != A:
                        nxt = b
                    next_exit[r, b] = nxt
            k = len(rows)
            new = dict(vid=self.next_vid + np.arange(k), route=route, rzone=np.where(route >= 0, st.zone[route], -1),
                       next_exit=next_exit, rlen=np.array([len(p) for p, _, _ in rows]), hop=np.zeros(k, dtype=int),
                       s=np.zeros(k), vel=np.array([v for _, v, _ in rows]), svc=np.array([s for _, _, s in rows]),
                       host=np.full(k, A), age=np.zeros(k, dtype=int))
            self.next_vid += k
            for f in self._FIELDS:
                setattr(self, f, np.concatenate([getattr(self, f), new[f]]))
        return failed

    def _move(self):
        """One slot of driving: age, move (front first, respecting capacity), finish trips, start new ones."""
        c, st = self.cfg, self.st
        self.age = self.age + 1
        expired = self.age > c.max_trip_slots
        self._keep(~expired)
        self.s = self.s + self.vel
        blk = self.block()
        occ = np.bincount(blk, minlength=st.n_edges)
        arrived = np.zeros(len(self.s), dtype=bool)
        crossing = np.flatnonzero(self.s >= BLOCK)
        blocked = 0
        for i in crossing[np.argsort(-self.s[crossing], kind="stable")]:
            h = self.hop[i]
            if h + 2 >= self.rlen[i]:  # the end of this block is the destination
                arrived[i] = True
                occ[blk[i]] -= 1
                continue
            nxt = st.edge[self.route[i, h + 1], self.route[i, h + 2]]
            if c.block_capacity and occ[nxt] >= c.block_capacity:
                self.s[i] = BLOCK  # wait at the intersection
                blocked += 1
                continue
            occ[blk[i]] -= 1
            occ[nxt] += 1
            self.hop[i] = h + 1
            self.s[i] -= BLOCK
        self._keep(~arrived)
        not_started = self._spawn(self.np_random.poisson(c.arrival_rate), occ)
        self.last_move = dict(blocked=blocked, crossings=len(crossing), expired=int(expired.sum()),
                              arrived=int(arrived.sum()), not_started=not_started)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = self.cfg
        self._empty()
        self.next_vid = 0
        for _ in range(c.warmup_slots):
            self._move()
        x, y = self.positions()
        self.host = zone_of(x, y)  # start with every instance in the zone of its vehicle
        self.backlog = np.zeros(N_SERVICE)
        self.bg = np.clip(self.np_random.normal(c.bg_mean, c.bg_std), 0, c.bg_max)
        self.t = 0
        self._cache = None
        return self._obs(), {}

    # ---- one slot -------------------------------------------------------------------------------
    def _prep(self):
        """Everything about the current slot that does not depend on the action."""
        if self._cache is not None:
            return self._cache
        c, st = self.cfg, self.st
        x, y = self.positions()
        zone = zone_of(x, y)
        rsu = rsu_of(x, y, zone)
        forced = (self.host != A) & (zone != self.host) & (zone != A)  # the network rule moves these
        count_all = np.zeros((N_RSU_ALL, N_SERVICE, N_HOST))
        np.add.at(count_all, (rsu, self.svc, self.host), 1)
        count = count_all.copy()
        np.add.at(count, (rsu[forced], self.svc[forced], self.host[forced]), -1)

        # Expected crossing out of A: zone entered and slots until then (negative once crossed).
        in_a = zone == A
        out = np.select([zone == N, zone == E, zone == S], [y - ZONE_LEN, x - ZONE_LEN, -y], -x)
        tte, pred = -out / self.vel, zone.copy()
        i = np.flatnonzero(in_a)
        if c.route_aware:
            m = self.next_exit[i, self.hop[i]]
            dist = (m - self.hop[i]) * BLOCK + BLOCK / 2 - self.s[i]
            pred[i] = self.rzone[i, m + 1]
        else:
            pred[i] = st.edge_heading[self.block()[i]]
            dist = np.select([pred[i] == N, pred[i] == E, pred[i] == S],
                             [ZONE_LEN - y[i], ZONE_LEN - x[i], y[i]], x[i])
        tte[i] = dist / self.vel[i]

        cand, removed = [], []
        for d, k in zip(GROUP_HOST, GROUP_SERVICE):
            idx = np.flatnonzero((self.host == A) & (self.svc == k) & (pred == d) & (tte < c.mig_window))
            idx = idx[np.argsort(tte[idx], kind="stable")]
            cum = np.zeros((len(idx) + 1, N_RSU_ALL))
            cum[np.arange(1, len(idx) + 1), rsu[idx]] = 1
            cand.append(idx)
            removed.append(cum.cumsum(0))

        # Each neighbour fixes its CRBs per user at the start of the slot, from the users it serves.
        upload = self.nominal_upload(count.sum(2))
        crb_user = np.zeros((N_HOST, N_SERVICE))
        for h in NEIGHBOURS:
            rows = count[:, :, h].sum(1) > 0  # RSUs where h serves nobody add nothing to the search
            if rows.any():
                crb_user[h] = best_levels(count[rows, :, h], upload[rows] + (c.backhaul * RSU_HOP[rows, h])[:, None],
                                          c.crb_n - self.bg[h - 1])
        self._cache = dict(count=count, count_all=count_all, zone=zone, rsu=rsu, forced=forced, tte=tte, pred=pred,
                           cand=cand, removed=removed, n_cand=np.array([len(j) for j in cand]),
                           crb_user=crb_user, n_forced=int(forced.sum()))
        return self._cache

    def _resolve(self, actions):
        c, p = self.cfg, self._prep()
        return slot.resolve(actions, count=p["count"], removed=p["removed"], n_cand=p["n_cand"],
                            group_service=GROUP_SERVICE, n_rsu_a=N_RSU_ZONE, rsu_hop=RSU_HOP,
                            host_crb_user=p["crb_user"], backlog=self.backlog, crb_a=c.crb_a, q_max=c.q_max,
                            backhaul=c.backhaul, c_mig=c.c_mig, c_backlog=c.c_backlog, n_forced=p["n_forced"])

    def evaluate(self, actions):
        """Reward that each action (one per row) would get in the current slot. Does not step."""
        return self._resolve(actions)["reward"]

    def step(self, action):
        c, p = self.cfg, self._prep()
        res = self._resolve(action)
        n_mig, n, delay = res["n_mig"][0], res["n"][0], res["delay"][0]
        info = dict(
            users=len(self.s), migrations=int(n_mig.sum()) + p["n_forced"], forced=p["n_forced"],
            remote=float((n * (RSU_HOP > 0)[:, None, :]).sum()),
            utility=float((n * res["utility"][0]).sum()),
            violations=float((n * (delay > TAU_MAX)).sum() + n_mig.sum() + p["n_forced"]),
            backlog=float(res["backlog"][0].sum()),
            **service_delays(n, delay, np.bincount(GROUP_SERVICE, weights=n_mig, minlength=N_SERVICE)
                             + np.bincount(self.svc[p["forced"]], minlength=N_SERVICE)),
        )
        for g, h in enumerate(GROUP_HOST):
            self.host[p["cand"][g][:n_mig[g]]] = h
        self.host[p["forced"]] = p["zone"][p["forced"]]
        self.backlog = res["backlog"][0]
        self._move()
        info.update(blocked=self.last_move["blocked"], crossings=self.last_move["crossings"],
                    expired=self.last_move["expired"], not_started=self.last_move["not_started"])
        self.bg = np.clip(np.asarray(c.bg_mean) + c.bg_rho * (self.bg - np.asarray(c.bg_mean))
                          + self.np_random.normal(0, c.bg_std, 4), 0, c.bg_max)
        self.t += 1
        self._cache = None
        return self._obs(), float(res["reward"][0]), self.t >= c.n_slots, False, info

    # ---- observation ----------------------------------------------------------------------------
    def _obs(self):
        """59 features (+36 with group_obs), each divided by a fixed typical size."""
        c, p = self.cfg, self._prep()
        ca = p["count_all"]
        on_a, in_a = self.host == A, p["zone"] == A
        leaving = []
        for d in NEIGHBOURS:
            soon = on_a & in_a & (p["pred"] == d)
            leaving += [(soon & (p["tte"] < 1)).sum(), (soon & (p["tte"] < 2)).sum(), (on_a & (p["zone"] == d)).sum()]
        group = []
        if c.group_obs:  # per migration group: candidates across, crossing within 1 slot, within 1-2 slots
            for idx in p["cand"]:
                t = p["tte"][idx]
                group += [(t < 0).sum(), ((0 <= t) & (t < 1)).sum(), (1 <= t).sum()]
        return np.concatenate([
            ca[:N_RSU_ZONE].sum(2).ravel() / 5,  # vehicles per RSU of A and service (12)
            ca[N_RSU_ZONE:].sum(2).reshape(4, N_RSU_ZONE, N_SERVICE).sum(1).ravel() / 5,  # per neighbour, service (12)
            ca.sum(0).T.ravel() / 15,  # instances hosted per server and service (15)
            self.backlog / 15,  # queued tasks per service (3)
            np.array(leaving) / 10,  # per direction: A's instances leaving within 1, 2 slots, already across (12)
            (c.crb_n - self.bg) / C_BAR,  # free CRBs per neighbour (4)
            [self.t / c.n_slots],  # time (1)
            np.array(group) / 5,  # (36, or 0)
        ]).astype(np.float32)

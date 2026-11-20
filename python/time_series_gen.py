"""Base simulation that generates a vehicle-count time series (port of the time_series_gen.jl Pluto notebook).

Vehicles drive along a 5 km road covered by 5 RSUs (one edge server). Each slot we record,
per RSU and service, the number of vehicles, plus the allocations of the current/next server
and the number of vehicles about to leave the server ("rem_time_2").
"""
import argparse
import json
from dataclasses import dataclass, field

import numpy as np

from mec.data import DATA_DIR


@dataclass(frozen=True)
class Service:
    service_indx: int
    data_size: int  # In MB
    crb_needed: int
    thresh: float
    max_thresh: float


SERVICE_SET = tuple(Service(i, 40, 2, 0.2, 0.35) for i in (1, 2, 3))

SLOT_DUR = 1.5  # in mins
RSU_R = 0.5  # In km
ROAD_LEN = 5  # In km


@dataclass
class Vehicle:
    veh_id: int
    service: Service
    position: float
    velocity: float
    rsu_id: int
    edge_id: int


@dataclass
class RSU:
    rsu_id: int
    position: float
    vehicles: list = field(default_factory=list)


class Simulator:
    def __init__(self, rng, n_rsus=5):
        self.rng = rng
        self.n_rsus = n_rsus

    def velocity(self):
        # truncated(Normal(32, 4); lower = 24, upper = 40)
        while True:
            v = self.rng.normal(32, 4)
            if 24 <= v <= 40:
                return v

    def service(self):
        return SERVICE_SET[self.rng.integers(len(SERVICE_SET))]

    def find_all_vehs(self, rsu):
        """Find all vehicles under the coverage of the RSU."""
        rsu.vehicles = [v for v in self.vehicles if abs(rsu.position - v.position) <= RSU_R]
        for v in rsu.vehicles:
            v.rsu_id = rsu.rsu_id

    def reset(self, n_vehs=30):
        self.rsus = [RSU(i, 0.5 + (i - 1)) for i in range(1, self.n_rsus + 1)]
        positions = np.arange(0, 5.25, 0.25)  # 0:0.25:5
        self.vehicles = [Vehicle(i, self.service(), self.rng.choice(positions), self.velocity(), 0, 1)
                         for i in range(1, n_vehs + 1)]
        for rsu in self.rsus:
            self.find_all_vehs(rsu)
        self.step_no = 0

    def gen_vehs(self, n):
        positions = np.arange(0, 1.125, 0.125)  # 0:0.125:1
        return [Vehicle(i, self.service(), self.rng.choice(positions), self.velocity(), 1, 1)
                for i in range(1, n + 1)]

    def rem_time(self, duration):
        """Vehicles (all hosted on the one edge server) that leave within `duration` slots."""
        return [v for v in self.vehicles if ((ROAD_LEN - v.position) / v.velocity) * 60 / SLOT_DUR < duration]

    def update(self, new_vehs):
        for v in self.vehicles:
            v.position += v.velocity * (SLOT_DUR / 60)
        n_left = sum(v.position > ROAD_LEN for v in self.vehicles)
        self.vehicles = [v for v in self.vehicles if v.position <= ROAD_LEN] + new_vehs
        for rsu in self.rsus:
            self.find_all_vehs(rsu)
        self.step_no += 1
        return n_left  # The number of vehicles which have left


def generate(rng, n_init=25, inject_rate=5, alloc_rate=15, alloc_rate_2=20, t_slots=40):
    sim = Simulator(rng)
    sim.reset(n_init)
    info = {"allocs": [], "allocs_2": [], "rem_time_2": []}
    for r in range(1, sim.n_rsus + 1):
        for a in range(1, len(SERVICE_SET) + 1):
            info[f"({r}, {a})"] = []
    for _ in range(t_slots):
        for r, rsu in enumerate(sim.rsus, 1):
            for a, app in enumerate(SERVICE_SET, 1):
                info[f"({r}, {a})"].append(sum(v.service == app for v in rsu.vehicles))
        new_vehs = sim.gen_vehs(rng.poisson(inject_rate))
        info["allocs"].append(int(rng.poisson(alloc_rate)))
        info["allocs_2"].append(int(rng.poisson(alloc_rate_2)))
        info["rem_time_2"].append(len(sim.rem_time(2)))
        sim.update(new_vehs)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", help="output json, e.g. base_series_5.json (relative paths go in Code/time_series_data)")
    p.add_argument("--n-init", type=int, default=25, help="vehicles on the road at t=0")
    p.add_argument("--inject", type=float, default=5, help="Poisson rate of new vehicles per slot")
    p.add_argument("--alloc", type=float, default=15, help="Poisson rate of 'allocs'")
    p.add_argument("--alloc2", type=float, default=20, help="Poisson rate of 'allocs_2' (next server)")
    p.add_argument("--slots", type=int, default=40)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    info = generate(np.random.default_rng(args.seed), args.n_init, args.inject, args.alloc, args.alloc2, args.slots)
    out = DATA_DIR / args.output if "/" not in args.output else args.output
    with open(out, "w") as f:
        json.dump(info, f)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

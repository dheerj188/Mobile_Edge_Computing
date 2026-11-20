"""Environment types, attributes and useful functions (port of environment.jl)."""
import math
from dataclasses import dataclass

import numpy as np

from .constants import transmit_rate

# --- EnvParams ---
SLOT_DUR = 1.5  # In minutes
RSU_R = 0.5  # In Kilometers
N_RSU = 5  # number of RSUs
B_BAR = 50  # Max number of BRBs
C_BAR = 100  # MAX number of CRBs


# --- ServiceType ---
@dataclass(frozen=True)
class Service:
    service_indx: int
    data_size: float  # In Mb
    crb_needed: float  # In Gcycles i.e x10^9
    thresh: float
    max_thresh: float


SERVICE_SET = (
    Service(1, 4.0, 0.5, 0.35, 0.5),
    Service(2, 6.0, 0.6, 0.35, 0.5),
    Service(3, 8.0, 0.8, 0.35, 0.5),
)
N_SERVICE = len(SERVICE_SET)

N_STATE = N_SERVICE * N_RSU + 2
N_ACTION = N_SERVICE * N_RSU + N_SERVICE + 1


# --- MobileUser ---
@dataclass
class User:
    rsu_id: int
    service: Service
    BRB: int
    CRB: int
    mig_service: bool


def action_mapper(x):
    """Map op from neural network to a workable form.

    Keeps the dtype of x (float32 from the actor, float64 for noised actions),
    so the floors in snapshot() round exactly as they do in Julia.
    """
    x = np.asarray(x).reshape(-1)
    assert len(x) == N_SERVICE * N_RSU + N_SERVICE + 1
    action = []
    for rsu_indx in range(N_RSU):
        rsu_allocs = x[rsu_indx * N_SERVICE: rsu_indx * N_SERVICE + N_SERVICE].copy()
        # Normalize the allocations to sum to 1
        rsu_allocs = rsu_allocs / rsu_allocs.sum()
        action.append(rsu_allocs)
    crb_allocs = x[N_RSU * N_SERVICE: N_RSU * N_SERVICE + N_SERVICE].copy()
    # Normalize the CRB allocations to sum to 1
    crb_allocs = crb_allocs / crb_allocs.sum()
    action.append(crb_allocs)
    mig_fraction = x[-1]
    action.append(mig_fraction)
    return action


def _floor_ints(a):
    return [math.floor(v) for v in a]


def snapshot(state, action):
    """Generate a snapshot of the environment given the state and action."""
    state = [int(v) for v in state]
    users = []
    users_per_service = [0] * N_SERVICE
    # Allocate B/W
    for rsu_indx in range(N_RSU):
        # Convert the fractional allocations to integers
        rsu_allocs = _floor_ints(action[rsu_indx] * B_BAR)
        for app_indx, app in enumerate(SERVICE_SET):
            veh_cnt = state[rsu_indx * N_SERVICE + app_indx]  # Get count of vehicles
            users_per_service[app_indx] += veh_cnt
            for _ in range(veh_cnt):
                brb = rsu_allocs[app_indx] // veh_cnt
                users.append(User(rsu_indx + 1, app, brb, 0, False))
    # Sample some users for migration
    # And give them their CRB which is allocated equally
    w = state[N_RSU * N_SERVICE]
    mig_cnt = math.floor(w * action[-1])
    mig_users = []
    if mig_cnt > 0 and w > 0:
        y = state[-1]  # Allocs of next server..
        mig_candidates = [u for u in users if u.rsu_id == 5 or u.rsu_id == 4]
        if mig_cnt > len(mig_candidates):  # Julia raises a BoundsError here
            raise IndexError(f"mig_cnt={mig_cnt} > {len(mig_candidates)} candidates")
        # Sample users based on service "weight" in ascending order (stable sort, as in Julia).
        # (The Julia code also has random sampling and descending order commented out.)
        mig_users = sorted(mig_candidates, key=lambda u: u.service.service_indx)[:mig_cnt]
        for user in mig_users:
            # Due to migrations we have now freed up some CRBs
            users_per_service[user.service.service_indx - 1] -= 1
            user.CRB = y // len(mig_users)  # Integer division: cannot allocate fraction of BRB/CRB
            user.mig_service = True
    # Allocate the CRBs to the remaining vehicles
    crb_allocs = _floor_ints(action[N_RSU] * C_BAR)
    for app_indx, app in enumerate(SERVICE_SET):
        for user in users:
            if not user.mig_service and user.service == app:
                user.CRB = crb_allocs[app_indx] // users_per_service[app_indx]
    return users


def service_delay(service, brb, crb):
    bv = service.data_size * 1e6
    r = transmit_rate(200, brb)
    return bv / r + (service.crb_needed / crb)


def utility_of(service, brb, crb):
    """Utility U_{v,t} of a user running `service` with the given BRB/CRB."""
    tau = service.thresh
    tau_m = service.max_thresh
    if brb == 0 or crb == 0:  # utility for failing to allocate resources
        return 0
    d = service_delay(service, brb, crb)
    return 1.0 if d < tau else 0.0 if d > tau_m else -(d - tau_m) / (tau_m - tau)


def utility(user):
    return utility_of(user.service, user.BRB, user.CRB)


def reward(state, action):
    return sum(utility(u) for u in snapshot(state, action))

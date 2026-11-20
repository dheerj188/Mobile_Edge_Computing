"""Per-user migration environment for the DQN baseline (port of environment_dqn.jl).

The state for this environment is of form
    [#Vehicles_under_RSU, #Vehicles_under_server, #Allocations_made_by_next_server, #Service_id]
Action is of the form
    [Migrate_service::Bool]
"""
from dataclasses import dataclass

from .env import B_BAR, C_BAR, N_RSU, N_SERVICE, SERVICE_SET, Service, utility_of

ACTION_SPACE = [False, True]


@dataclass
class User:
    service: Service
    BRB: int
    CRB: int
    migrate_service: bool


def reward(user):
    return utility_of(user.service, user.BRB, user.CRB)


def build_slot(series, ep, t, choose):
    """Build the users of slot t (0-based) of episode ep and pick an action for each.

    `choose(s)` maps a 4-dim state to a migrate decision. Returns
    (users, states, next_states, terminated), after allocating CRBs. This is the
    per-slot logic that training_dqn.jl / testing_dqn.jl repeat inline.
    """
    def loads(tt):
        return [tuple(series[f"({r}, {i})"][ep][tt] for i in range(1, N_SERVICE + 1))
                for r in range(1, N_RSU + 1)]

    n_t = len(series["allocs_2"][ep])
    rsu_loads = loads(t)
    server_load = sum(sum(l) for l in rsu_loads)
    next_server_allocs = series["allocs_2"][ep][t]
    if t < n_t - 1:
        rsu_loads_n = loads(t + 1)
        server_load_n = sum(sum(l) for l in rsu_loads_n)
        next_server_allocs_n = series["allocs_2"][ep][t + 1]
        terminated = False
    else:
        rsu_loads_n, server_load_n, next_server_allocs_n = rsu_loads, server_load, next_server_allocs
        terminated = True

    users, states, next_states = [], [], []
    for rsu_id in range(N_RSU):
        rsu_state = rsu_loads[rsu_id]
        rsu_load = sum(rsu_state)
        rsu_load_n = sum(rsu_loads_n[rsu_id])
        for service_id in range(1, N_SERVICE + 1):
            for _ in range(rsu_state[service_id - 1]):
                veh = User(SERVICE_SET[service_id - 1], B_BAR // rsu_load, 0, False)
                s = [rsu_load, server_load, next_server_allocs, service_id]
                veh.migrate_service = choose(s)
                users.append(veh)
                states.append(s)
                next_states.append([rsu_load_n, server_load_n, next_server_allocs_n, service_id])

    n_migs = sum(u.migrate_service for u in users)
    rem = server_load - n_migs
    crb_per_veh = C_BAR // (rem if rem != 0 else 1)
    crb_per_veh_mig = next_server_allocs // (n_migs if n_migs > 0 else 1)
    for user in users:
        user.CRB = crb_per_veh_mig if user.migrate_service else crb_per_veh
    return users, states, next_states, terminated

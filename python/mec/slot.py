"""The maths of one slot, for any number of RSUs, servers and migration groups.

`ClosedLoopEnv._resolve` (the corridor) is the special case of 10 RSUs, 2 hosts and one migration group
per service; `GridEnv` uses this with 20 RSUs, 5 hosts and 12 groups. A test checks the two agree.

Host 0 is the agent's server. Its RSUs are the first `n_rsu_a`; their BRB split and its CRB split come
from the action. Every other RSU splits its BRBs in proportion to users x `brb_weight`, and every other
host gives each user of service k `host_crb_user[h, k]` CRBs (decided before the slot).
"""
import numpy as np

from .closed_loop import DATA_BITS, EPS, RATE_PER_BRB, WORK, _simplex, brb_per_user, user_utility
from .env import N_SERVICE


def resolve(actions, *, count, removed, n_cand, group_service, n_rsu_a, rsu_hop, host_crb_user, backlog,
            crb_a, q_max, backhaul, c_mig, c_backlog, n_forced=0, brb_weight=DATA_BITS):
    """Allocations, delays and reward of the slot for a batch of actions (P x n_act).

    count[r, k, h]   active users under RSU r, of service k, hosted on h (instances that are down this
                     slot for a reason other than the action are already left out)
    removed[g][n, r] how many of the first n candidates of migration group g are under RSU r
    n_cand[g]        number of candidates of group g; group_service[g] is the service of group g
    rsu_hop[r, h]    zone hops between RSU r and host h; each costs `backhaul` seconds
    n_forced         migrations that happen whatever the action (charged c_mig each)
    """
    n_rsu, n_host = count.shape[0], count.shape[2]
    n_brb = n_rsu_a * N_SERVICE
    a = np.asarray(actions, dtype=np.float64).reshape(-1, n_brb + N_SERVICE + len(group_service))
    n_act = len(a)
    brb_share = _simplex(a[:, :n_brb].reshape(n_act, n_rsu_a, N_SERVICE))
    crb_share = _simplex(a[:, n_brb:n_brb + N_SERVICE])
    mig_frac = np.clip(a[:, n_brb + N_SERVICE:], 0.0, 1.0)

    # Migrating instances are down for this slot: they use no BRBs and no CRBs.
    n_mig = np.floor(mig_frac * n_cand + 0.5).astype(int)
    gone = np.zeros((n_act, n_rsu, N_SERVICE))
    for g, k in enumerate(group_service):
        gone[:, :, k] += removed[g][n_mig[:, g]]
    n_a = count[:, :, 0] - gone
    n_other = count[:, :, 1:]
    n_all = n_a + n_other.sum(-1)

    brb_user = np.concatenate([brb_per_user(n_all[:, :n_rsu_a], brb_share),
                               brb_per_user(n_all[:, n_rsu_a:], n_all[:, n_rsu_a:] * brb_weight)], 1)

    # CRBs of the agent's server: queued tasks first (one CRB each), the rest shared by the current users.
    users_a = n_a.sum(1)
    crb = np.floor(crb_share * crb_a + EPS)
    left = crb - np.minimum(backlog, crb)
    crb_a_user = np.where((users_a > 0) & (left >= users_a), left // np.maximum(users_a, 1), 0)
    new_backlog = np.clip(backlog + users_a - crb, 0, q_max)

    crb_user = np.concatenate([crb_a_user[:, None, :],
                               np.broadcast_to(host_crb_user[1:], (n_act, n_host - 1, N_SERVICE))], 1)
    with np.errstate(divide="ignore"):
        upload = DATA_BITS / (brb_user * RATE_PER_BRB)
        delay = (upload[..., None] + (WORK / crb_user).transpose(0, 2, 1)[:, None]
                 + (backhaul * rsu_hop)[None, :, None, :])  # (P, RSU, service, host); inf = nothing allocated
    n = np.concatenate([n_a[..., None], np.broadcast_to(n_other, (n_act,) + n_other.shape)], -1)
    utility = user_utility(delay)
    reward = (n * utility).sum((1, 2, 3)) - c_mig * (n_mig.sum(1) + n_forced) - c_backlog * new_backlog.sum(1)
    return dict(reward=reward, n_mig=n_mig, backlog=new_backlog, n=n, delay=delay, utility=utility)

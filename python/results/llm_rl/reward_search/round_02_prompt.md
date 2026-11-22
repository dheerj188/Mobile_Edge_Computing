## Results so far (score = true discounted return of the trained policy on the validation episodes)
| id | round | idea | score | per seed | vs no shaping | curve (episode 0 -> end) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | shaping mean / std / mean abs (true r per step) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1c1 | 1 | Remote-serving penalty plus a penalty for neighbour-hosted instances without a matching vehicle in that zone (vehicle turned or came back), which flags upcoming forced migrations or backhaul from migrating too early. | 1198.8 | 1201, 1197 | +14.1 | 1251 -> 1196 -> 1175 -> 1170 -> 1199 | 6.12 | 0.95 | 10.0 | 1.2 | 0.182 | +0.11 / 1.85 / 1.37 (42.6) |
| r1c2 | 1 | Look ahead by service: across candidates are penalised more for heavier services (more likely to exceed 0.5 s when remote), and imminent leavers (tte<1) get a small anticipatory penalty, with backlog added. | 1192.6 | 1193, 1192 | +7.9 | 1251 -> 1170 -> 1178 -> 1188 -> 1193 | 6.11 | 0.96 | 10.5 | 1.6 | 0.182 | +0.11 / 1.61 / 1.20 (42.7) |
| no_shaping | 0 | plain TD3 (Phi = 0) | 1184.8 | 1176, 1194 | +0.0 | 1251 -> 1170 -> 1175 -> 1182 -> 1185 | 6.42 | 1.08 | 10.3 | 0.1 | 0.189 | - |
| r1c0 | 1 | Penalise each instance still hosted on A whose vehicle has already crossed into a neighbour zone (remote, +1 hop, likely a lost utility), so migrating it pays off in the slot the decision is made. | 1162.6 | 1133, 1193 | -22.1 | 1251 -> 1183 -> 1165 -> 1175 -> 1163 | 5.87 | 0.82 | 10.1 | 5.5 | 0.199 | +0.06 / 1.51 / 1.13 (42.4) |
| r1c3 | 1 | Short-horizon value estimate: expected per-slot utility of current hosting (on-A users count fully, remote ones nearly zero, neighbour-hosted ones weighted by that neighbour's free compute), scaled by a capped 3-slot horizon that shrinks near the episode end. | 1161.3 | 1152, 1170 | -23.4 | 1251 -> 1162 -> 1191 -> 1161 -> 1161 | 6.58 | 1.13 | 10.1 | 0.1 | 0.205 | -2.09 / 4.80 / 3.55 (42.5) |

## Code of the best 4 potentials
### r1c1 (score 1198.8): Remote-serving penalty plus a penalty for neighbour-hosted instances without a matching vehicle in that zone (vehicle turned or came back), which flags upcoming forced migrations or backhaul from migrating too early.
```python
def potential(s):
    remote = 0.0
    mismatch = 0.0
    for d in ('N', 'E', 'S', 'W'):
        remote += s['leaving'][d]['across']
        inst = sum(s['instances_on'][d])
        veh = sum(s['vehicles_zone'][d])
        mismatch += max(0, inst - veh)
    return -0.8 * remote - 0.4 * mismatch
```
### r1c2 (score 1192.6): Look ahead by service: across candidates are penalised more for heavier services (more likely to exceed 0.5 s when remote), and imminent leavers (tte<1) get a small anticipatory penalty, with backlog added.
```python
def potential(s):
    w = {1: 0.6, 2: 0.8, 3: 1.0}
    phi = 0.0
    for g in s['groups']:
        k = g['service']
        phi -= w[k] * g['across'] + 0.25 * w[k] * g['within_1']
    phi -= 0.03 * sum(s['backlog'])
    return phi
```
### r1c0 (score 1162.6): Penalise each instance still hosted on A whose vehicle has already crossed into a neighbour zone (remote, +1 hop, likely a lost utility), so migrating it pays off in the slot the decision is made.
```python
def potential(s):
    remote = 0.0
    for d in ('N', 'E', 'S', 'W'):
        remote += s['leaving'][d]['across']
    return -0.8 * remote - 0.02 * sum(s['backlog'])
```
### r1c3 (score 1161.3): Short-horizon value estimate: expected per-slot utility of current hosting (on-A users count fully, remote ones nearly zero, neighbour-hosted ones weighted by that neighbour's free compute), scaled by a capped 3-slot horizon that shrinks near the episode end.
```python
def potential(s):
    n_left = max(0.0, 40.0 * (1.0 - s['t']))
    h = min(3.0, n_left)
    across = 0.0
    for d in ('N', 'E', 'S', 'W'):
        across += s['leaving'][d]['across']
    on_a = sum(s['instances_on']['A'])
    good = on_a - across + 0.1 * across
    for d in ('N', 'E', 'S', 'W'):
        inst = sum(s['instances_on'][d])
        veh = sum(s['vehicles_zone'][d])
        ok = min(inst, veh)
        frac = min(1.0, s['free_crb'][d] / 50.0)
        good += ok * (0.6 + 0.4 * frac) + 0.5 * max(0, inst - veh)
    est = good - 0.02 * sum(s['backlog'])
    return 0.3 * h * est
```

Propose 4 new potentials. Make them different from each other and from what has been tried: refine the best, and also test at least one different idea.
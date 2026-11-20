## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r5c0 | 5 | Push r4c3 further along both congestion axes: a steeper vehicle-count response (0.12 per extra vehicle under A) and per-service backlog response (0.2 per queued task) around a slightly lower base (0.25), with a wider clip, to see whether the trend of gains continues. | 1183.42 | +57.13 +/- 5.33 | 4.72 | 0.00 | 0.2 | 1.7 | 0.189 | 0.30 |
| r4c3 | 4 | Stronger version of r3c2: a steeper response to A's vehicle count (0.1 per extra vehicle) and to each service's own backlog (0.15 per queued task) around a lower base, testing whether both congestion signals are under-weighted. | 1182.47 | +56.18 +/- 5.24 | 4.71 | 0.00 | 0.1 | 2.0 | 0.191 | 0.30 |
| r3c2 | 3 | Per-service congestion: start from r2c0's load-based threshold and raise each service's threshold by its own queued backlog on A, so the service whose compute is backing up leaves A earlier while the others stay longer. | 1181.40 | +55.11 +/- 5.09 | 4.71 | 0.00 | 0.1 | 2.0 | 0.193 | 0.35 |
| r4c0 | 4 | r3c2 plus B-awareness: an early migration only moves the vehicle onto B one slot sooner, so when B has little free compute (below 40 of 100 blocks) the threshold is lowered to keep near-edge instances on A one slot longer. | 1181.40 | +55.11 +/- 5.09 | 4.71 | 0.00 | 0.1 | 2.0 | 0.193 | 0.35 |
| r4c1 | 4 | r3c2 with a two-step ending: in the second-to-last slot use theta 0, so near-edge vehicles are served by A now and remotely in the last slot instead of paying c_mig plus a down slot; in the last slot use -1 as before. | 1181.23 | +54.94 +/- 5.13 | 4.65 | 0.00 | 0.2 | 2.1 | 0.193 | 0.34 |
| r5c3 | 5 | Look-ahead load: besides A's current vehicle count, use the predicted count for next slot (vehicles in RSUs 1-4 plus about 5 new arrivals), so theta rises when A will stay crowded after the near-edge vehicles leave. | 1179.67 | +53.38 +/- 5.34 | 4.70 | 0.00 | 0.1 | 2.1 | 0.188 | 0.28 |
| r5c1 | 5 | r4c3 with a continuous B-headroom term: migrate a little earlier when B has plenty of free compute and a little later when it is scarce (0.006 per block away from 50), instead of r4c0's cutoff at 40 blocks, which never changed any decision. | 1179.62 | +53.33 +/- 5.09 | 4.73 | 0.00 | 0.2 | 1.9 | 0.194 | 0.41 |
| r4c2 | 4 | Per-service crowding: on top of the shared load response, each service's threshold rises with how many vehicles of that same service are under A, relative to an even third of the total, so a crowded service frees A earlier while a sparse one keeps its users on A one slot longer. | 1179.44 | +53.15 +/- 5.17 | 4.72 | 0.00 | 0.2 | 2.1 | 0.194 | 0.36 |
| r2c0 | 2 | Steeper version of r1c2: the threshold reacts more strongly to how many vehicles are under A (0.08 per extra vehicle, clipped to [0, 1.2]), and in the final slot it is set to -1, because a migration then costs c_mig plus a lost slot of service and its benefit would only arrive after the episode ends. | 1179.02 | +52.73 +/- 4.89 | 4.73 | 0.00 | 0.1 | 1.9 | 0.196 | 0.42 |
| r3c1 | 3 | Even steeper load response than r2c0 (0.12 per extra vehicle under A, clipped to [0, 1.4]) to test whether the gain from 0.05 to 0.08 continues, plus the last-slot rule. | 1178.99 | +52.70 +/- 4.61 | 4.74 | 0.00 | 0.4 | 1.6 | 0.196 | 0.44 |
| r3c0 | 3 | r2c0 with the end-of-episode rule widened to roughly the last two slots: a migration costs c_mig plus one down slot (about 1.5), and it needs about 3 remaining slots of better service to pay back, so near the end we stop migrating. | 1178.89 | +52.60 +/- 4.88 | 4.65 | 0.00 | 0.3 | 2.1 | 0.196 | 0.38 |
| r3c3 | 3 | Load measured by the compute and upload demand of vehicles physically under A, weighted per service, with per-service offsets: heavy service 3 (largest burden on A) migrates a bit earlier and light service 1 a bit later, on top of the load response, plus the last-slot rule. | 1178.84 | +52.55 +/- 4.55 | 4.72 | 0.00 | 0.1 | 1.9 | 0.197 | 0.43 |
| r2c2 | 2 | Combine two congestion signals on A: the threshold rises with the vehicle count above 31 and with A's queued backlog above its usual ~2.5 tasks, so instances leave earlier whenever A is congested, plus the last-slot rule. | 1178.52 | +52.23 +/- 4.80 | 4.71 | 0.00 | 0.1 | 2.5 | 0.196 | 0.33 |
| r5c2 | 5 | Asymmetric load response: keep instances on A late (theta 0.15) while A is at or below normal load, and raise theta steeply (0.15 per vehicle) only once A is over about 29 vehicles, since early migration helps only when A is actually congested. | 1175.92 | +49.63 +/- 4.12 | 4.74 | 0.00 | 0.4 | 1.5 | 0.197 | 0.48 |
| r2c1 | 2 | r1c2 unchanged except for the last-slot rule (threshold -1 when t >= 0.97), which isolates the gain from not paying for migrations whose benefit falls after the episode ends. | 1175.18 | +48.89 +/- 3.98 | 4.72 | 0.00 | 0.1 | 2.3 | 0.197 | 0.42 |
| r1c2 | 1 | A-load-adaptive threshold: when more vehicles than usual (about 31) are under A, migrate earlier to free A's bandwidth and compute; when fewer, keep instances on A longer. | 1173.62 | +47.33 +/- 3.84 | 4.86 | 0.00 | 0.0 | 2.3 | 0.198 | 0.46 |
| r2c3 | 2 | Different load signal: measure A's load by the upload demand of the instances it actually hosts (4/6/8 Mb weights, which also counts instances whose vehicles have already passed 5 km), and migrate earlier when that demand exceeds its typical ~186 Mb, plus the last-slot rule. | 1169.10 | +42.81 +/- 3.62 | 4.72 | 0.00 | 0.1 | 2.2 | 0.201 | 0.52 |
| const_0.5 | 0 | constant threshold 0.5 | 1166.56 | +40.27 +/- 2.43 | 4.85 | 0.00 | 0.0 | 2.7 | 0.200 | 0.50 |
| r1c3 | 1 | B-capacity-aware threshold: use 0.5 normally, but drop to 0.1 when B has little free compute, so instances reach a congested B as late as possible. | 1166.56 | +40.27 +/- 2.43 | 4.85 | 0.00 | 0.0 | 2.7 | 0.200 | 0.50 |
| r1c1 | 1 | Backlog-adaptive threshold: stay near 0.25 when A's queue is empty and move toward 1.0 as A's backlog grows, since early migration relieves A. | 1164.45 | +38.16 +/- 5.29 | 4.84 | 0.00 | 0.0 | 2.7 | 0.198 | 0.35 |
| r1c0 | 1 | Refine the best constant by setting the threshold per service: the heavy service 3 (8 Mb, 0.8 Gc) burdens A most, so it migrates earlier, while the light service 1 stays on A longer. | 1164.41 | +38.12 +/- 2.60 | 4.84 | 0.00 | 0.0 | 2.7 | 0.202 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1154.91 | +28.62 +/- 7.69 | 4.77 | 0.00 | 0.0 | 6.2 | 0.205 | 0.00 |
| rule | 0 | constant threshold 1.0 | 1126.29 | +0.00 +/- 0.00 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 1.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1090.52 | -35.77 +/- 4.07 | 4.96 | 0.00 | 2.4 | 0.5 | 0.246 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1021.79 | -104.50 +/- 7.58 | 5.02 | 0.00 | 4.8 | 0.2 | 0.283 | 2.00 |

## Code of the best 4
### r5c0 (score 1183.42): Push r4c3 further along both congestion axes: a steeper vehicle-count response (0.12 per extra vehicle under A) and per-service backlog response (0.2 per queued task) around a slightly lower base (0.25), with a wider clip, to see whether the trend of gains continues.
```python
def policy(s):
    # last slot: a migration's benefit would fall after the episode ends
    if s['t'] >= 0.97:
        return [-1.0 for _ in s['groups']]
    # vehicles currently in A's zone (RSUs 1-5)
    n_a = sum(sum(r) for r in s['vehicles_rsu'][:5])
    # steeper load response around a lower base
    base = 0.25 + 0.12 * (n_a - 31)
    out = []
    for g in s['groups']:
        # this service's queue on A: leave A earlier when it builds up
        b = s['backlog'][g['service'] - 1]
        out.append(min(1.3, max(0.0, base + 0.2 * b)))
    return out
```
### r4c3 (score 1182.47): Stronger version of r3c2: a steeper response to A's vehicle count (0.1 per extra vehicle) and to each service's own backlog (0.15 per queued task) around a lower base, testing whether both congestion signals are under-weighted.
```python
def policy(s):
    if s['t'] >= 0.97:
        return [-1.0 for _ in s['groups']]
    n_a = sum(sum(r) for r in s['vehicles_rsu'][:5])
    # steeper load response, lower base to stay centred near the usual theta
    base = 0.3 + 0.1 * (n_a - 31)
    out = []
    for g in s['groups']:
        b = s['backlog'][g['service'] - 1]
        out.append(min(1.2, max(0.0, base + 0.15 * b)))
    return out
```
### r3c2 (score 1181.40): Per-service congestion: start from r2c0's load-based threshold and raise each service's threshold by its own queued backlog on A, so the service whose compute is backing up leaves A earlier while the others stay longer.
```python
def policy(s):
    n_a = sum(sum(r) for r in s['vehicles_rsu'][:5])
    if s['t'] >= 0.97:
        return [-1.0 for _ in s['groups']]
    # shared base: r2c0's load response, slightly lowered to leave room for the backlog term
    base = 0.4 + 0.08 * (n_a - 31)
    out = []
    for g in s['groups']:
        k = g['service']
        # tasks of this service queued on A: migrate it earlier when its queue builds up
        b = s['backlog'][k - 1]
        out.append(min(1.2, max(0.0, base + 0.1 * b)))
    return out
```
### r4c0 (score 1181.40): r3c2 plus B-awareness: an early migration only moves the vehicle onto B one slot sooner, so when B has little free compute (below 40 of 100 blocks) the threshold is lowered to keep near-edge instances on A one slot longer.
```python
def policy(s):
    if s['t'] >= 0.97:
        return [-1.0 for _ in s['groups']]
    # vehicles currently in A's zone (RSUs 1-5)
    n_a = sum(sum(r) for r in s['vehicles_rsu'][:5])
    # B congested: delay arrivals at B by lowering theta
    b_short = max(0, 40 - s['free_crb_B'])
    base = 0.4 + 0.08 * (n_a - 31) - 0.01 * b_short
    out = []
    for g in s['groups']:
        k = g['service']
        # this service's queue on A: leave A earlier when it builds up
        b = s['backlog'][k - 1]
        out.append(min(1.2, max(0.0, base + 0.1 * b)))
    return out
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
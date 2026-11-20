## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r7c3 | 7 | Test whether r6c3 under-uses the neighbour-headroom signal by widening its range: theta runs from 0.4 for a saturated neighbour to 1.2 for a roomy one, instead of 0.5 to 1.1, with the A-pressure shift unchanged. | 1277.29 | +23.01 +/- 2.70 | 5.98 | 0.63 | 3.8 | 0.3 | 0.150 | 0.69 |
| r7c0 | 7 | Refine r6c3 by measuring A's pressure on the load A will still carry after this slot. Instances whose vehicles are already across or within one slot of the edge will be migrated anyway, so they are subtracted from instances_on A. A burst of departures then does not also push the remaining vehicles out early. | 1276.39 | +22.10 +/- 3.09 | 5.95 | 0.61 | 3.7 | 0.3 | 0.150 | 0.66 |
| r7c1 | 7 | Refine r6c3's neighbour headroom by adding half of the A-hosted vehicles about to cross into d within one slot to the projected neighbour load. They will arrive there next slot, and the half weight reflects that some of them turn. | 1276.25 | +21.96 +/- 2.63 | 5.96 | 0.61 | 3.7 | 0.3 | 0.151 | 0.67 |
| r6c3 | 6 | Measure A's pressure by the instances A actually serves (instances_on A, which includes remote vehicles already in neighbour zones) blended with the vehicles under A. Remote instances consume A's compute too, so a pile-up of them should trigger earlier offloading. Neighbour headroom is as in r5c3. | 1275.89 | +21.60 +/- 2.55 | 5.96 | 0.62 | 3.8 | 0.3 | 0.151 | 0.68 |
| r5c3 | 5 | Measure per-instance headroom against projected neighbour load. Our vehicles already in zone d will end up hosted there, so the divisor is the larger of the instances hosted on d and our vehicles in zone d. This stops a neighbour with many pending arrivals from looking roomy. The rest is r4c1. | 1274.55 | +20.26 +/- 2.27 | 6.01 | 0.66 | 3.9 | 0.3 | 0.154 | 0.75 |
| r6c0 | 6 | Keep r5c3 but make the end-of-episode rule two-stage. In the very last slot nothing migrates (theta -1). In the slot before it, theta is 0, so vehicles already across still move: they are served poorly from A anyway, and one well-served final slot can repay c_mig. Pre-crossing candidates are no longer migrated in that slot. | 1274.50 | +20.21 +/- 2.31 | 6.03 | 0.66 | 3.9 | 0.3 | 0.155 | 0.77 |
| r4c1 | 4 | Keep r3c0's structure but react more strongly to A's pressure. The shift is 0.25 for crowding and 0.05 per backlog task, and the clamp widens to [0.2, 1.4], because the A-pressure term was what gave the top policies their gains. | 1274.44 | +20.15 +/- 2.35 | 6.01 | 0.66 | 3.9 | 0.3 | 0.155 | 0.75 |
| r5c0 | 5 | Continue the trend from r3c0 to r4c1, where a stronger reaction to A's pressure scored higher, by pushing the shift to 0.35 for crowding and 0.07 per backlog task with a clamp of [0.1, 1.5], to see whether the gain keeps growing or saturates. | 1274.38 | +20.09 +/- 2.51 | 6.02 | 0.67 | 4.0 | 0.3 | 0.156 | 0.74 |
| r5c1 | 5 | Make A's pressure interact with neighbour headroom: scale r4c1's shift by (0.5 + headroom), so a crowded A offloads early mainly into roomy neighbours and barely pushes instances into congested ones. | 1274.19 | +19.91 +/- 2.20 | 6.01 | 0.66 | 3.9 | 0.3 | 0.155 | 0.75 |
| r4c0 | 4 | Refine r3c0 by measuring A's pressure as the average of two signals: vehicle crowding (r3c0) and the Gcycle-weighted compute demand of instances hosted on A (r3c3). The blended neighbour headroom and the late-episode cutoff are unchanged. | 1273.93 | +19.65 +/- 2.46 | 5.99 | 0.64 | 3.8 | 0.3 | 0.153 | 0.74 |
| r3c0 | 3 | Refine the top two by blending r1c3's raw free-block headroom with r2c1's free-blocks-per-hosted-instance headroom, then add r2c2's small shift for A's crowding and backlog. | 1273.49 | +19.21 +/- 2.34 | 6.01 | 0.65 | 3.9 | 0.3 | 0.154 | 0.75 |
| r4c2 | 4 | Make A's pressure shift service-aware. Each group's shift is scaled by its service's Gcycles relative to the mean, and that service's own backlog is added. Offloading a heavy instance relieves A's compute more, so heavy services respond more to A's pressure; a light service waits longer and avoids turn-induced forced moves. | 1273.34 | +19.06 +/- 2.49 | 6.00 | 0.65 | 3.8 | 0.3 | 0.155 | 0.75 |
| r5c2 | 5 | Test the reverse of r1c1's per-service offsets on top of r4c1. A light service 1 instance is served well by any neighbour and suffers more from the extra hop, so it migrates 0.1 earlier. A heavy service 3 instance needs scarce neighbour compute, so it migrates 0.1 later. | 1273.17 | +18.88 +/- 2.13 | 6.01 | 0.65 | 4.0 | 0.3 | 0.155 | 0.75 |
| r6c2 | 6 | Combine r5c3's two headroom views by geometric mean instead of the arithmetic mean. A neighbour then counts as roomy only if it has both many free blocks and many free blocks per projected user, so either kind of congestion delays migration. | 1273.07 | +18.78 +/- 2.40 | 6.05 | 0.69 | 4.1 | 0.3 | 0.156 | 0.78 |
| r4c3 | 4 | Use r3c0 as the base and add two safeguards. When a neighbour is nearly saturated (under 2 free blocks per hosted instance), only vehicles already across migrate (theta 0), so we do not pay for vehicles that may still turn. In slots 36-37, theta is capped at 0.5 because few slots remain to pay a migration back. | 1273.01 | +18.73 +/- 2.77 | 5.98 | 0.65 | 3.9 | 0.4 | 0.152 | 0.66 |
| r6c1 | 6 | Make r5c3's response to A's crowding asymmetric. A crowded A raises theta strongly (0.35), since offloading frees compute that everyone needs. A quiet A lowers theta only mildly (0.1), because a remote instance often misses 0.5 s even when A is idle. | 1271.97 | +17.68 +/- 2.67 | 6.04 | 0.68 | 4.1 | 0.3 | 0.157 | 0.79 |
| r3c3 | 3 | Measure A's pressure by the compute demand of the instances it hosts (instances weighted by Gcycles) plus backlog, not by vehicle count. Offload earlier when A's compute is oversubscribed and later when A is idle, on top of r2c1's per-instance neighbour headroom. | 1271.63 | +17.35 +/- 3.08 | 5.94 | 0.60 | 3.7 | 0.3 | 0.151 | 0.66 |
| r2c2 | 2 | Keep r1c3's neighbour-headroom scaling and add a small shift for A's own pressure: a crowded A or a backlog raises theta a little, a quiet A lowers it. | 1267.47 | +13.19 +/- 2.31 | 6.08 | 0.72 | 4.2 | 0.3 | 0.159 | 0.83 |
| r2c1 | 2 | Scale theta by the free compute per instance already hosted on that neighbour rather than raw free blocks, since our migrated instances share the free blocks. | 1265.29 | +11.00 +/- 3.68 | 5.94 | 0.59 | 3.6 | 0.4 | 0.155 | 0.68 |
| r1c3 | 1 | Scale each direction's threshold by how much compute that neighbour has free for us. Migrate early (up to 1.1) into roomy neighbours and later (down to 0.5) into congested ones, where a migrated instance would be served poorly. Also no migrations in the last two slots. | 1264.63 | +10.34 +/- 2.46 | 6.06 | 0.70 | 4.1 | 0.3 | 0.158 | 0.84 |
| r2c3 | 2 | Taper migrations toward the episode end instead of a hard cutoff. Few remaining slots give less payback for a migration, so in the last ~5 slots theta shrinks toward 0 before going to -1. Neighbour-headroom scaling from r1c3 sets the base. | 1263.51 | +9.23 +/- 2.38 | 6.03 | 0.70 | 4.2 | 0.3 | 0.158 | 0.82 |
| r2c0 | 2 | Refine r1c3 with a wider range keyed to neighbour headroom. Theta runs from 0.4 for a congested neighbour to 1.1 at 50+ free blocks. Keep the no-migration rule for the last two slots. | 1263.49 | +9.20 +/- 3.62 | 5.98 | 0.63 | 3.7 | 0.5 | 0.157 | 0.73 |
| r7c2 | 7 | Use a different structure: compare the compute share a migrated instance would get on neighbour d with the share it gets on A. A's share is 100 blocks over A's Gcycle-weighted instance load, and d's share is free blocks over d's projected users. Theta rises with the log of the ratio, so we migrate early exactly when the neighbour serves better than A. | 1261.82 | +7.54 +/- 4.35 | 5.88 | 0.54 | 3.4 | 0.5 | 0.152 | 0.54 |
| r3c1 | 3 | Count headroom per instance after this slot's arrivals: divide free blocks by the instances already hosted plus the candidates in that direction about to migrate (across + within_1), so a burst of exits does not swamp a neighbour. | 1261.56 | +7.28 +/- 4.71 | 5.91 | 0.57 | 3.5 | 1.0 | 0.156 | 0.67 |
| r3c2 | 3 | Make headroom service-aware: a heavy service needs more compute blocks to meet the delay limit on a neighbour, so it needs more free blocks per instance before it migrates early. Light services need fewer. | 1260.13 | +5.85 +/- 4.77 | 5.93 | 0.58 | 3.6 | 1.1 | 0.156 | 0.68 |
| r1c0 | 1 | Keep theta 1.0 but stop migrating in the last two slots. There a migration costs c_mig plus a lost slot and has almost no future slots left to pay back. | 1256.86 | +2.58 +/- 1.03 | 6.11 | 0.74 | 4.1 | 0.3 | 0.164 | 0.90 |
| r1c2 | 1 | Adapt theta to A's load. More vehicles under A or a compute backlog push theta above 1 to offload sooner; a quiet A lets instances stay longer to avoid forced migrations. Also no migrations in the last two slots. | 1256.10 | +1.82 +/- 2.55 | 6.16 | 0.78 | 4.5 | 0.2 | 0.167 | 0.89 |
| rule | 0 | constant threshold 1.0 | 1254.28 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| r1c1 | 1 | Use a different threshold per service. Light service 1 tolerates the extra hop from A, so it migrates later and avoids turn-induced forced moves. Heavy service 3 misses the delay limit remotely and loads A's compute, so it migrates earlier. Also no migrations in the last two slots. | 1248.90 | -5.38 +/- 2.58 | 6.11 | 0.75 | 4.4 | 0.3 | 0.166 | 0.84 |
| const_0.5 | 0 | constant threshold 0.5 | 1235.27 | -19.02 +/- 7.96 | 6.02 | 0.51 | 3.1 | 2.0 | 0.164 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1180.39 | -73.90 +/- 14.03 | 5.97 | 0.51 | 3.1 | 5.4 | 0.186 | 0.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1165.47 | -88.81 +/- 4.86 | 6.98 | 1.24 | 8.0 | 0.0 | 0.211 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1093.19 | -161.10 +/- 7.41 | 7.29 | 1.47 | 10.7 | 0.0 | 0.246 | 2.00 |

## Code of the best 4
### r7c3 (score 1277.29): Test whether r6c3 under-uses the neighbour-headroom signal by widening its range: theta runs from 0.4 for a saturated neighbour to 1.2 for a roomy one, instead of 0.5 to 1.1, with the A-pressure shift unchanged.
```python
def policy(s):
    if s['t'] >= 0.945:
        return [-1.0 for _ in s['groups']]
    n_a = sum(sum(r) for r in s['vehicles_A_rsu'])
    n_inst = sum(s['instances_on']['A'])
    load = max(-1.0, min(1.0, (0.5 * n_a + 0.5 * n_inst - 33.0) / 10.0))
    b = min(sum(s['backlog']), 5)
    shift = 0.25 * load + 0.05 * b
    out = []
    for g in s['groups']:
        d = g['direction']
        free = s['free_crb'][d]
        users = max(sum(s['instances_on'][d]), sum(s['vehicles_zone'][d]))
        f_raw = max(0.0, min(1.0, free / 40.0))
        f_inst = max(0.0, min(1.0, free / (1.0 + users) / 8.0))
        frac = 0.5 * (f_raw + f_inst)
        out.append(max(0.2, min(1.4, 0.4 + 0.8 * frac + shift)))  # wider headroom range
    return out
```
### r7c0 (score 1276.39): Refine r6c3 by measuring A's pressure on the load A will still carry after this slot. Instances whose vehicles are already across or within one slot of the edge will be migrated anyway, so they are subtracted from instances_on A. A burst of departures then does not also push the remaining vehicles out early.
```python
def policy(s):
    if s['t'] >= 0.945:
        return [-1.0 for _ in s['groups']]
    n_a = sum(sum(r) for r in s['vehicles_A_rsu'])
    n_inst = sum(s['instances_on']['A'])
    going = sum(L['across'] + L['within_1'] for L in s['leaving'].values())  # leave A this slot anyway
    load = max(-1.0, min(1.0, (0.5 * n_a + 0.5 * (n_inst - going) - 30.0) / 10.0))
    b = min(sum(s['backlog']), 5)
    shift = 0.25 * load + 0.05 * b
    out = []
    for g in s['groups']:
        d = g['direction']
        free = s['free_crb'][d]
        users = max(sum(s['instances_on'][d]), sum(s['vehicles_zone'][d]))
        f_raw = max(0.0, min(1.0, free / 40.0))
        f_inst = max(0.0, min(1.0, free / (1.0 + users) / 8.0))
        frac = 0.5 * (f_raw + f_inst)
        out.append(max(0.2, min(1.4, 0.5 + 0.6 * frac + shift)))
    return out
```
### r7c1 (score 1276.25): Refine r6c3's neighbour headroom by adding half of the A-hosted vehicles about to cross into d within one slot to the projected neighbour load. They will arrive there next slot, and the half weight reflects that some of them turn.
```python
def policy(s):
    if s['t'] >= 0.945:
        return [-1.0 for _ in s['groups']]
    n_a = sum(sum(r) for r in s['vehicles_A_rsu'])
    n_inst = sum(s['instances_on']['A'])
    load = max(-1.0, min(1.0, (0.5 * n_a + 0.5 * n_inst - 33.0) / 10.0))
    b = min(sum(s['backlog']), 5)
    shift = 0.25 * load + 0.05 * b
    out = []
    for g in s['groups']:
        d = g['direction']
        free = s['free_crb'][d]
        users = max(sum(s['instances_on'][d]), sum(s['vehicles_zone'][d]))
        users = users + 0.5 * s['leaving'][d]['within_1']  # imminent arrivals, discounted for turns
        f_raw = max(0.0, min(1.0, free / 40.0))
        f_inst = max(0.0, min(1.0, free / (1.0 + users) / 8.0))
        frac = 0.5 * (f_raw + f_inst)
        out.append(max(0.2, min(1.4, 0.5 + 0.6 * frac + shift)))
    return out
```
### r6c3 (score 1275.89): Measure A's pressure by the instances A actually serves (instances_on A, which includes remote vehicles already in neighbour zones) blended with the vehicles under A. Remote instances consume A's compute too, so a pile-up of them should trigger earlier offloading. Neighbour headroom is as in r5c3.
```python
def policy(s):
    if s['t'] >= 0.945:
        return [-1.0 for _ in s['groups']]
    n_a = sum(sum(r) for r in s['vehicles_A_rsu'])
    n_inst = sum(s['instances_on']['A'])
    load = max(-1.0, min(1.0, (0.5 * n_a + 0.5 * n_inst - 33.0) / 10.0))  # served users on A
    b = min(sum(s['backlog']), 5)
    shift = 0.25 * load + 0.05 * b
    out = []
    for g in s['groups']:
        d = g['direction']
        free = s['free_crb'][d]
        users = max(sum(s['instances_on'][d]), sum(s['vehicles_zone'][d]))
        f_raw = max(0.0, min(1.0, free / 40.0))
        f_inst = max(0.0, min(1.0, free / (1.0 + users) / 8.0))
        frac = 0.5 * (f_raw + f_inst)
        out.append(max(0.2, min(1.4, 0.5 + 0.6 * frac + shift)))
    return out
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
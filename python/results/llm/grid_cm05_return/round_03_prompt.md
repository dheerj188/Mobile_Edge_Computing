## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r2c2 | 2 | Keep r1c3's neighbour-headroom scaling and add a small shift for A's own pressure: a crowded A or a backlog raises theta a little, a quiet A lowers it. | 1267.47 | +13.19 +/- 2.31 | 6.08 | 0.72 | 4.2 | 0.3 | 0.159 | 0.83 |
| r2c1 | 2 | Scale theta by the free compute per instance already hosted on that neighbour rather than raw free blocks, since our migrated instances share the free blocks. | 1265.29 | +11.00 +/- 3.68 | 5.94 | 0.59 | 3.6 | 0.4 | 0.155 | 0.68 |
| r1c3 | 1 | Scale each direction's threshold by how much compute that neighbour has free for us. Migrate early (up to 1.1) into roomy neighbours and later (down to 0.5) into congested ones, where a migrated instance would be served poorly. Also no migrations in the last two slots. | 1264.63 | +10.34 +/- 2.46 | 6.06 | 0.70 | 4.1 | 0.3 | 0.158 | 0.84 |
| r2c3 | 2 | Taper migrations toward the episode end instead of a hard cutoff. Few remaining slots give less payback for a migration, so in the last ~5 slots theta shrinks toward 0 before going to -1. Neighbour-headroom scaling from r1c3 sets the base. | 1263.51 | +9.23 +/- 2.38 | 6.03 | 0.70 | 4.2 | 0.3 | 0.158 | 0.82 |
| r2c0 | 2 | Refine r1c3 with a wider range keyed to neighbour headroom. Theta runs from 0.4 for a congested neighbour to 1.1 at 50+ free blocks. Keep the no-migration rule for the last two slots. | 1263.49 | +9.20 +/- 3.62 | 5.98 | 0.63 | 3.7 | 0.5 | 0.157 | 0.73 |
| r1c0 | 1 | Keep theta 1.0 but stop migrating in the last two slots. There a migration costs c_mig plus a lost slot and has almost no future slots left to pay back. | 1256.86 | +2.58 +/- 1.03 | 6.11 | 0.74 | 4.1 | 0.3 | 0.164 | 0.90 |
| r1c2 | 1 | Adapt theta to A's load. More vehicles under A or a compute backlog push theta above 1 to offload sooner; a quiet A lets instances stay longer to avoid forced migrations. Also no migrations in the last two slots. | 1256.10 | +1.82 +/- 2.55 | 6.16 | 0.78 | 4.5 | 0.2 | 0.167 | 0.89 |
| rule | 0 | constant threshold 1.0 | 1254.28 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| r1c1 | 1 | Use a different threshold per service. Light service 1 tolerates the extra hop from A, so it migrates later and avoids turn-induced forced moves. Heavy service 3 misses the delay limit remotely and loads A's compute, so it migrates earlier. Also no migrations in the last two slots. | 1248.90 | -5.38 +/- 2.58 | 6.11 | 0.75 | 4.4 | 0.3 | 0.166 | 0.84 |
| const_0.5 | 0 | constant threshold 0.5 | 1235.27 | -19.02 +/- 7.96 | 6.02 | 0.51 | 3.1 | 2.0 | 0.164 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1180.39 | -73.90 +/- 14.03 | 5.97 | 0.51 | 3.1 | 5.4 | 0.186 | 0.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1165.47 | -88.81 +/- 4.86 | 6.98 | 1.24 | 8.0 | 0.0 | 0.211 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1093.19 | -161.10 +/- 7.41 | 7.29 | 1.47 | 10.7 | 0.0 | 0.246 | 2.00 |

## Code of the best 4
### r2c2 (score 1267.47): Keep r1c3's neighbour-headroom scaling and add a small shift for A's own pressure: a crowded A or a backlog raises theta a little, a quiet A lowers it.
```python
def policy(s):
    if s['t'] >= 0.945:
        return [-1.0 for _ in s['groups']]
    n_a = sum(sum(r) for r in s['vehicles_A_rsu'])
    load = max(-1.0, min(1.0, (n_a - 31.0) / 10.0))  # -1 quiet .. +1 crowded
    b = min(sum(s['backlog']), 5)
    shift = 0.15 * load + 0.03 * b  # small nudge from A's pressure
    out = []
    for g in s['groups']:
        frac = max(0.0, min(1.0, s['free_crb'][g['direction']] / 40.0))
        theta = 0.5 + 0.6 * frac + shift
        out.append(max(0.3, min(1.3, theta)))
    return out
```
### r2c1 (score 1265.29): Scale theta by the free compute per instance already hosted on that neighbour rather than raw free blocks, since our migrated instances share the free blocks.
```python
def policy(s):
    if s['t'] >= 0.945:
        return [-1.0 for _ in s['groups']]
    out = []
    for g in s['groups']:
        d = g['direction']
        free = s['free_crb'][d]
        hosted = sum(s['instances_on'][d])
        per_inst = free / (1.0 + hosted)  # blocks a newcomer could roughly get
        frac = max(0.0, min(1.0, per_inst / 8.0))  # 8+ blocks per instance = comfortable
        out.append(0.5 + 0.6 * frac)
    return out
```
### r1c3 (score 1264.63): Scale each direction's threshold by how much compute that neighbour has free for us. Migrate early (up to 1.1) into roomy neighbours and later (down to 0.5) into congested ones, where a migrated instance would be served poorly. Also no migrations in the last two slots.
```python
def policy(s):
    if s['t'] >= 0.945:
        return [-1.0 for _ in s['groups']]
    out = []
    for g in s['groups']:
        free = s['free_crb'][g['direction']]
        frac = max(0.0, min(1.0, free / 40.0))  # 40+ free blocks counts as roomy
        out.append(0.5 + 0.6 * frac)
    return out
```
### r2c3 (score 1263.51): Taper migrations toward the episode end instead of a hard cutoff. Few remaining slots give less payback for a migration, so in the last ~5 slots theta shrinks toward 0 before going to -1. Neighbour-headroom scaling from r1c3 sets the base.
```python
def policy(s):
    t = s['t']
    if t >= 0.945:
        return [-1.0 for _ in s['groups']]
    # Payback window shrinks near the end: scale theta down linearly over the last ~5 slots.
    taper = max(0.0, min(1.0, (0.945 - t) / 0.08))
    out = []
    for g in s['groups']:
        frac = max(0.0, min(1.0, s['free_crb'][g['direction']] / 40.0))
        base = 0.5 + 0.6 * frac
        out.append(base * (0.4 + 0.6 * taper))
    return out
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
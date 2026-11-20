## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r1c3 | 1 | Scale each direction's threshold by how much compute that neighbour has free for us. Migrate early (up to 1.1) into roomy neighbours and later (down to 0.5) into congested ones, where a migrated instance would be served poorly. Also no migrations in the last two slots. | 1264.63 | +10.34 +/- 2.46 | 6.06 | 0.70 | 4.1 | 0.3 | 0.158 | 0.84 |
| r1c0 | 1 | Keep theta 1.0 but stop migrating in the last two slots. There a migration costs c_mig plus a lost slot and has almost no future slots left to pay back. | 1256.86 | +2.58 +/- 1.03 | 6.11 | 0.74 | 4.1 | 0.3 | 0.164 | 0.90 |
| r1c2 | 1 | Adapt theta to A's load. More vehicles under A or a compute backlog push theta above 1 to offload sooner; a quiet A lets instances stay longer to avoid forced migrations. Also no migrations in the last two slots. | 1256.10 | +1.82 +/- 2.55 | 6.16 | 0.78 | 4.5 | 0.2 | 0.167 | 0.89 |
| rule | 0 | constant threshold 1.0 | 1254.28 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| r1c1 | 1 | Use a different threshold per service. Light service 1 tolerates the extra hop from A, so it migrates later and avoids turn-induced forced moves. Heavy service 3 misses the delay limit remotely and loads A's compute, so it migrates earlier. Also no migrations in the last two slots. | 1248.90 | -5.38 +/- 2.58 | 6.11 | 0.75 | 4.4 | 0.3 | 0.166 | 0.84 |
| const_0.5 | 0 | constant threshold 0.5 | 1235.27 | -19.02 +/- 7.96 | 6.02 | 0.51 | 3.1 | 2.0 | 0.164 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1180.39 | -73.90 +/- 14.03 | 5.97 | 0.51 | 3.1 | 5.4 | 0.186 | 0.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1165.47 | -88.81 +/- 4.86 | 6.98 | 1.24 | 8.0 | 0.0 | 0.211 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1093.19 | -161.10 +/- 7.41 | 7.29 | 1.47 | 10.7 | 0.0 | 0.246 | 2.00 |

## Code of the best 4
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
### r1c0 (score 1256.86): Keep theta 1.0 but stop migrating in the last two slots. There a migration costs c_mig plus a lost slot and has almost no future slots left to pay back.
```python
def policy(s):
    # Near the end of the episode a migration (0.5 cost + one lost slot) cannot be repaid by later slots.
    if s['t'] >= 0.945:
        return [-1.0 for _ in s['groups']]
    return [1.0 for _ in s['groups']]
```
### r1c2 (score 1256.10): Adapt theta to A's load. More vehicles under A or a compute backlog push theta above 1 to offload sooner; a quiet A lets instances stay longer to avoid forced migrations. Also no migrations in the last two slots.
```python
def policy(s):
    if s['t'] >= 0.945:
        return [-1.0 for _ in s['groups']]
    n_a = sum(sum(r) for r in s['vehicles_A_rsu'])
    load = max(-1.0, min(1.0, (n_a - 31.0) / 10.0))  # -1 quiet .. +1 crowded
    b = sum(s['backlog'])
    theta = 1.0 + 0.3 * load + 0.05 * min(b, 6)
    theta = max(0.6, min(1.5, theta))
    return [theta for _ in s['groups']]
```
### rule (score 1254.28): constant threshold 1.0
```python
def policy(s):
    # The best fixed rule: migrate an instance once its vehicle is less than 1 slot from the edge.
    return [1.0 for _ in s["groups"]]
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
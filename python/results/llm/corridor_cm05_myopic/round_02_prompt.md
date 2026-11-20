## Results so far (12 training episodes; score = mean one-slot reward on the rule's states; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r1c2 | 1 | Keep instances on A by default, but when A is congested let service 3 (heaviest, 8 Mb / 0.8 Gcycles) migrate near the edge, which frees A's bandwidth and compute for the remaining users in this slot. | 45.35 | +4.70 +/- 0.12 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.89 |
| const_0.0 | 0 | constant threshold 0.0 | 45.31 | +4.66 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 0.00 |
| r1c0 | 1 | Never migrate (theta -1 for every service): on the rule's states almost every candidate is still before 5 km, so a migration only costs c_mig plus a lost slot of utility without removing any backhaul penalty. | 45.31 | +4.66 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -1.00 |
| r1c1 | 1 | Refine the best constant downward to -0.5, still migrating instances clearly past the edge (they pay the +0.1 s backhaul and use A's compute) but none before it. | 45.31 | +4.66 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.50 |
| r1c3 | 1 | Scale a single threshold with A's load: never migrate when A has spare capacity, and allow migration of near-edge instances only in proportion to how overloaded A is. | 45.23 | +4.59 +/- 0.13 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.73 |
| const_0.5 | 0 | constant threshold 0.5 | 43.36 | +2.72 +/- 0.06 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 0.50 |
| rule | 0 | constant threshold 1.0 | 40.64 | +0.00 +/- 0.00 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 1.00 |
| const_1.5 | 0 | constant threshold 1.5 | 37.94 | -2.71 +/- 0.05 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 34.93 | -5.71 +/- 0.10 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 2.00 |

## Code of the best 4
### r1c2 (score 45.35): Keep instances on A by default, but when A is congested let service 3 (heaviest, 8 Mb / 0.8 Gcycles) migrate near the edge, which frees A's bandwidth and compute for the remaining users in this slot.
```python
def policy(s):
    out = []
    on_a = sum(s['instances_on']['A'])
    backlog = sum(s['backlog'])
    # A is congested when it hosts many instances or has queued work.
    congested = on_a > 34 or backlog > 4
    for g in s['groups']:
        if g['service'] == 3 and congested:
            out.append(0.5)  # shed heavy users that are about to leave anyway
        else:
            out.append(-1.0)  # otherwise migrating only costs c_mig and a lost slot
    return out
```
### const_0.0 (score 45.31): constant threshold 0.0
```python
def policy(s):
    return [0.0 for _ in s['groups']]
```
### r1c0 (score 45.31): Never migrate (theta -1 for every service): on the rule's states almost every candidate is still before 5 km, so a migration only costs c_mig plus a lost slot of utility without removing any backhaul penalty.
```python
def policy(s):
    # Lowest allowed threshold: migrate only instances already well past the edge (practically none).
    return [-1.0 for _ in s['groups']]
```
### r1c1 (score 45.31): Refine the best constant downward to -0.5, still migrating instances clearly past the edge (they pay the +0.1 s backhaul and use A's compute) but none before it.
```python
def policy(s):
    # Migrate only instances whose vehicle passed 5 km more than half a slot ago.
    return [-0.5 for _ in s['groups']]
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
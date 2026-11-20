## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r1c3 | 1 | Direction-specific theta scaled by the neighbour's free compute: migrate early towards neighbours with spare capacity, and late towards busy ones where a migrated instance may be poorly served. | 1261.83 | +7.54 +/- 3.80 | 6.07 | 0.62 | 3.6 | 0.5 | 0.160 | 0.79 |
| r1c1 | 1 | Raise theta when A is congested (backlog or many hosted instances) to offload A's compute earlier, and lower it slightly when A is lightly loaded to avoid premature migrations of vehicles that may turn back. | 1260.79 | +6.50 +/- 1.17 | 6.19 | 0.72 | 3.9 | 0.2 | 0.163 | 0.89 |
| r1c0 | 1 | Constant theta 1.0, except in the final slot where theta is -1, because a migration then costs c_mig and a lost slot with no future slot left to benefit. | 1255.42 | +1.14 +/- 0.63 | 6.22 | 0.74 | 4.0 | 0.2 | 0.165 | 0.95 |
| rule | 0 | constant threshold 1.0 | 1254.28 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| r1c2 | 1 | Service-specific thresholds: light service 1 tolerates the 1-hop penalty and needs little A compute, so migrate it later; heavy service 3 fails remotely and loads A, so migrate it earlier. | 1244.61 | -9.67 +/- 2.19 | 6.27 | 0.79 | 4.5 | 0.2 | 0.170 | 0.95 |
| const_0.5 | 0 | constant threshold 0.5 | 1235.27 | -19.02 +/- 7.96 | 6.02 | 0.51 | 3.1 | 2.0 | 0.164 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1180.39 | -73.90 +/- 14.03 | 5.97 | 0.51 | 3.1 | 5.4 | 0.186 | 0.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1165.47 | -88.81 +/- 4.86 | 6.98 | 1.24 | 8.0 | 0.0 | 0.211 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1093.19 | -161.10 +/- 7.41 | 7.29 | 1.47 | 10.7 | 0.0 | 0.246 | 2.00 |

## Code of the best 4
### r1c3 (score 1261.83): Direction-specific theta scaled by the neighbour's free compute: migrate early towards neighbours with spare capacity, and late towards busy ones where a migrated instance may be poorly served.
```python
def policy(s):
    out = []
    for g in s["groups"]:
        free = s["free_crb"][g["direction"]]
        # Linear in free capacity: 0.6 when the neighbour is full, 1.4 when it is empty.
        theta = 0.6 + 0.8 * min(1.0, max(0.0, free / 100.0))
        # Final slot: a migration has no future benefit.
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```
### r1c1 (score 1260.79): Raise theta when A is congested (backlog or many hosted instances) to offload A's compute earlier, and lower it slightly when A is lightly loaded to avoid premature migrations of vehicles that may turn back.
```python
def policy(s):
    backlog = sum(s["backlog"])
    n_on_A = sum(s["instances_on"]["A"])
    theta = 1.0
    # A queue is forming on A: hand leaving vehicles to neighbours sooner.
    if backlog > 1.0:
        theta += 0.3
    # A is lightly loaded: remote service from A is cheap, so wait a bit longer for turns to resolve.
    elif n_on_A < 25:
        theta -= 0.2
    # Final slot: a migration has no future benefit.
    if s["t"] > 0.96:
        theta = -1.0
    return [theta for _ in s["groups"]]
```
### r1c0 (score 1255.42): Constant theta 1.0, except in the final slot where theta is -1, because a migration then costs c_mig and a lost slot with no future slot left to benefit.
```python
def policy(s):
    # Final slot (t = 39/40): migrating only costs c_mig and a down slot, with no later slot to recover it.
    if s["t"] > 0.96:
        return [-1.0 for _ in s["groups"]]
    # Otherwise use the best fixed rule.
    return [1.0 for _ in s["groups"]]
```
### rule (score 1254.28): constant threshold 1.0
```python
def policy(s):
    # The best fixed rule: migrate an instance once its vehicle is less than 1 slot from the edge.
    return [1.0 for _ in s["groups"]]
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
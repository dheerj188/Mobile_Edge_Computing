## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r2c3 | 2 | Continuous A-load control: theta grows with the number of instances on A relative to its typical ~31 and with backlog, with a milder free-capacity tilt per direction, so offloading responds proportionally rather than in steps. | 1269.35 | +15.06 +/- 2.40 | 6.11 | 0.65 | 3.7 | 0.2 | 0.158 | 0.78 |
| r2c0 | 2 | Combine the two best signals additively: scale theta by the neighbour's free compute (as in r1c3) and shift it by A's congestion (as in r1c1), with no migrations in the final slot. | 1266.79 | +12.51 +/- 3.26 | 6.06 | 0.62 | 3.6 | 0.3 | 0.157 | 0.76 |
| r2c1 | 2 | Refine r1c3 with an end-of-episode taper: in the penultimate slot migrate only vehicles already across (one remaining slot barely repays c_mig plus a down slot), and none in the final slot. | 1265.46 | +11.17 +/- 3.23 | 6.00 | 0.63 | 3.7 | 0.3 | 0.157 | 0.78 |
| r1c3 | 1 | Direction-specific theta scaled by the neighbour's free compute: migrate early towards neighbours with spare capacity, and late towards busy ones where a migrated instance may be poorly served. | 1261.83 | +7.54 +/- 3.80 | 6.07 | 0.62 | 3.6 | 0.5 | 0.160 | 0.79 |
| r1c1 | 1 | Raise theta when A is congested (backlog or many hosted instances) to offload A's compute earlier, and lower it slightly when A is lightly loaded to avoid premature migrations of vehicles that may turn back. | 1260.79 | +6.50 +/- 1.17 | 6.19 | 0.72 | 3.9 | 0.2 | 0.163 | 0.89 |
| r2c2 | 2 | Reverse of the failed service split: light service 1 tolerates the 1-hop penalty and uses little of A's compute, so migrate it later (fewer forced migrations after turns), keeping the free-capacity scaling for services 2 and 3 and dropping the service-1 discount when A is queueing. | 1259.06 | +4.78 +/- 4.19 | 6.02 | 0.59 | 3.5 | 0.5 | 0.158 | 0.70 |
| r1c0 | 1 | Constant theta 1.0, except in the final slot where theta is -1, because a migration then costs c_mig and a lost slot with no future slot left to benefit. | 1255.42 | +1.14 +/- 0.63 | 6.22 | 0.74 | 4.0 | 0.2 | 0.165 | 0.95 |
| rule | 0 | constant threshold 1.0 | 1254.28 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| r1c2 | 1 | Service-specific thresholds: light service 1 tolerates the 1-hop penalty and needs little A compute, so migrate it later; heavy service 3 fails remotely and loads A, so migrate it earlier. | 1244.61 | -9.67 +/- 2.19 | 6.27 | 0.79 | 4.5 | 0.2 | 0.170 | 0.95 |
| const_0.5 | 0 | constant threshold 0.5 | 1235.27 | -19.02 +/- 7.96 | 6.02 | 0.51 | 3.1 | 2.0 | 0.164 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1180.39 | -73.90 +/- 14.03 | 5.97 | 0.51 | 3.1 | 5.4 | 0.186 | 0.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1165.47 | -88.81 +/- 4.86 | 6.98 | 1.24 | 8.0 | 0.0 | 0.211 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1093.19 | -161.10 +/- 7.41 | 7.29 | 1.47 | 10.7 | 0.0 | 0.246 | 2.00 |

## Code of the best 4
### r2c3 (score 1269.35): Continuous A-load control: theta grows with the number of instances on A relative to its typical ~31 and with backlog, with a milder free-capacity tilt per direction, so offloading responds proportionally rather than in steps.
```python
def policy(s):
    n_on_A = sum(s["instances_on"]["A"])
    backlog = sum(s["backlog"])
    # More users on A than usual means each gets less compute: offload earlier.
    load = 0.03 * (n_on_A - 31) + 0.1 * min(backlog, 3.0)
    out = []
    for g in s["groups"]:
        free = min(1.0, max(0.0, s["free_crb"][g["direction"]] / 100.0))
        # Milder tilt towards neighbours with spare compute: 0.8 (full) to 1.2 (empty).
        theta = 0.8 + 0.4 * free + load
        theta = min(1.5, max(0.5, theta))
        # Final slot: a migration has no future benefit.
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```
### r2c0 (score 1266.79): Combine the two best signals additively: scale theta by the neighbour's free compute (as in r1c3) and shift it by A's congestion (as in r1c1), with no migrations in the final slot.
```python
def policy(s):
    backlog = sum(s["backlog"])
    n_on_A = sum(s["instances_on"]["A"])
    # A congested: offload sooner; A lightly loaded: wait for turns to resolve.
    shift = 0.0
    if backlog > 1.0:
        shift = 0.3
    elif n_on_A < 25:
        shift = -0.2
    out = []
    for g in s["groups"]:
        free = min(1.0, max(0.0, s["free_crb"][g["direction"]] / 100.0))
        # 0.6 towards a full neighbour, 1.4 towards an empty one.
        theta = 0.6 + 0.8 * free + shift
        theta = min(1.6, max(0.4, theta))
        # Final slot: a migration has no future benefit.
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```
### r2c1 (score 1265.46): Refine r1c3 with an end-of-episode taper: in the penultimate slot migrate only vehicles already across (one remaining slot barely repays c_mig plus a down slot), and none in the final slot.
```python
def policy(s):
    out = []
    for g in s["groups"]:
        free = min(1.0, max(0.0, s["free_crb"][g["direction"]] / 100.0))
        # Linear in neighbour's free capacity: 0.6 when full, 1.4 when empty.
        theta = 0.6 + 0.8 * free
        # A queue on A: offload leaving vehicles a bit sooner.
        if sum(s["backlog"]) > 1.0:
            theta += 0.2
        # Penultimate slot: only vehicles already across are worth moving.
        if s["t"] > 0.94:
            theta = min(theta, 0.0)
        # Final slot: no future benefit at all.
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```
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

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
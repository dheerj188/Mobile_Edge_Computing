## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r1c3 | 1 | Adapt to A's load: when A hosts few instances and has no backlog, wait (theta near 0.5) to avoid forced migrations; when A is crowded or queuing tasks, offload earlier (up to 1.3). | 1265.04 | +10.76 +/- 2.76 | 6.17 | 0.71 | 4.0 | 0.2 | 0.162 | 0.82 |
| r1c1 | 1 | Scale each direction's threshold by that neighbour's free compute: migrate early (1.1) towards neighbours with plenty of room and late (0.5) towards congested ones; no migrations in the final slots. | 1256.05 | +1.76 +/- 6.35 | 6.00 | 0.58 | 3.4 | 1.3 | 0.159 | 0.67 |
| r1c0 | 1 | Keep the best rule (theta 1.0) but stop voluntary migrations in the final slots: a migration there pays c_mig and a lost slot, and the episode ends before the neighbour can serve the vehicle. | 1255.42 | +1.14 +/- 0.63 | 6.22 | 0.74 | 4.0 | 0.2 | 0.165 | 0.95 |
| rule | 0 | constant threshold 1.0 | 1254.28 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| r1c2 | 1 | Use a per-service threshold: heavy service 3 instances strain A's compute and go over 0.5 s with a hop, so move them earlier (1.25); light service 1 instances are cheap to keep, so move them later (0.7) to avoid forced re-migrations; no migrations in the final slots. | 1247.59 | -6.70 +/- 2.27 | 6.25 | 0.77 | 4.4 | 0.2 | 0.168 | 0.93 |
| const_0.5 | 0 | constant threshold 0.5 | 1235.27 | -19.02 +/- 7.96 | 6.02 | 0.51 | 3.1 | 2.0 | 0.164 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1180.39 | -73.90 +/- 14.03 | 5.97 | 0.51 | 3.1 | 5.4 | 0.186 | 0.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1165.47 | -88.81 +/- 4.86 | 6.98 | 1.24 | 8.0 | 0.0 | 0.211 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1093.19 | -161.10 +/- 7.41 | 7.29 | 1.47 | 10.7 | 0.0 | 0.246 | 2.00 |

## Code of the best 4
### r1c3 (score 1265.04): Adapt to A's load: when A hosts few instances and has no backlog, wait (theta near 0.5) to avoid forced migrations; when A is crowded or queuing tasks, offload earlier (up to 1.3).
```python
def policy(s):
    n_a = sum(s["instances_on"]["A"])
    backlog = sum(s["backlog"])
    # About 30 instances on A gives the rule's 1.0; fewer means A has spare capacity.
    theta = 0.5 + 0.05 * max(0.0, n_a - 20.0)
    # Queued tasks on A: offload sooner.
    if backlog > 0:
        theta += 0.3
    theta = min(1.3, theta)
    # Final slots: migrating cannot pay back.
    if s["t"] > 0.96:
        theta = -1.0
    return [theta for _ in s["groups"]]
```
### r1c1 (score 1256.05): Scale each direction's threshold by that neighbour's free compute: migrate early (1.1) towards neighbours with plenty of room and late (0.5) towards congested ones; no migrations in the final slots.
```python
def policy(s):
    out = []
    for g in s["groups"]:
        free = s["free_crb"][g["direction"]]
        # Fraction of the way from congested (20 free) to roomy (50 free).
        x = min(1.0, max(0.0, (free - 20.0) / 30.0))
        theta = 0.5 + 0.6 * x
        # Final slots: migrating cannot pay back.
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```
### r1c0 (score 1255.42): Keep the best rule (theta 1.0) but stop voluntary migrations in the final slots: a migration there pays c_mig and a lost slot, and the episode ends before the neighbour can serve the vehicle.
```python
def policy(s):
    # Base: best fixed rule.
    theta = 1.0
    # Final slots: little future left to recoup the migration cost and the lost slot, so migrate nothing.
    if s["t"] > 0.96:
        theta = -1.0
    return [theta for _ in s["groups"]]
```
### rule (score 1254.28): constant threshold 1.0
```python
def policy(s):
    # The best fixed rule: migrate an instance once its vehicle is less than 1 slot from the edge.
    return [1.0 for _ in s["groups"]]
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
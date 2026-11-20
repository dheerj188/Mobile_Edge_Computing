## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r2c2 | 2 | Use A's projected load for the next slot (instances on A minus those already across or leaving within a slot, plus about 6 new trips) to set theta, so A does not offload early when departures will relieve it anyway. | 1274.87 | +20.59 +/- 2.08 | 6.14 | 0.68 | 3.9 | 0.1 | 0.157 | 0.76 |
| r2c1 | 2 | r1c3's load-adaptive theta, tilted per direction by the neighbour's free compute: wait longer before moving to a congested neighbour, and move a little sooner to a roomy one. | 1269.70 | +15.41 +/- 3.42 | 6.16 | 0.70 | 4.0 | 0.2 | 0.159 | 0.79 |
| r1c3 | 1 | Adapt to A's load: when A hosts few instances and has no backlog, wait (theta near 0.5) to avoid forced migrations; when A is crowded or queuing tasks, offload earlier (up to 1.3). | 1265.04 | +10.76 +/- 2.76 | 6.17 | 0.71 | 4.0 | 0.2 | 0.162 | 0.82 |
| r2c0 | 2 | Refine r1c3: ramp theta more smoothly with A's instance count, and let the backlog push theta up in proportion to its size instead of by a fixed step, so mild queuing gives a small push and heavy queuing a large one. | 1264.66 | +10.37 +/- 2.27 | 6.17 | 0.70 | 4.0 | 0.2 | 0.163 | 0.83 |
| r2c3 | 2 | Make the per-service split depend on load: when A is busy, move heavy service-3 instances earliest because they strain compute; when A is idle, keep light service-1 instances longer to avoid forced re-migrations. | 1261.65 | +7.37 +/- 2.84 | 6.18 | 0.71 | 4.2 | 0.2 | 0.164 | 0.82 |
| r1c1 | 1 | Scale each direction's threshold by that neighbour's free compute: migrate early (1.1) towards neighbours with plenty of room and late (0.5) towards congested ones; no migrations in the final slots. | 1256.05 | +1.76 +/- 6.35 | 6.00 | 0.58 | 3.4 | 1.3 | 0.159 | 0.67 |
| r1c0 | 1 | Keep the best rule (theta 1.0) but stop voluntary migrations in the final slots: a migration there pays c_mig and a lost slot, and the episode ends before the neighbour can serve the vehicle. | 1255.42 | +1.14 +/- 0.63 | 6.22 | 0.74 | 4.0 | 0.2 | 0.165 | 0.95 |
| rule | 0 | constant threshold 1.0 | 1254.28 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| r1c2 | 1 | Use a per-service threshold: heavy service 3 instances strain A's compute and go over 0.5 s with a hop, so move them earlier (1.25); light service 1 instances are cheap to keep, so move them later (0.7) to avoid forced re-migrations; no migrations in the final slots. | 1247.59 | -6.70 +/- 2.27 | 6.25 | 0.77 | 4.4 | 0.2 | 0.168 | 0.93 |
| const_0.5 | 0 | constant threshold 0.5 | 1235.27 | -19.02 +/- 7.96 | 6.02 | 0.51 | 3.1 | 2.0 | 0.164 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1180.39 | -73.90 +/- 14.03 | 5.97 | 0.51 | 3.1 | 5.4 | 0.186 | 0.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1165.47 | -88.81 +/- 4.86 | 6.98 | 1.24 | 8.0 | 0.0 | 0.211 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1093.19 | -161.10 +/- 7.41 | 7.29 | 1.47 | 10.7 | 0.0 | 0.246 | 2.00 |

## Code of the best 4
### r2c2 (score 1274.87): Use A's projected load for the next slot (instances on A minus those already across or leaving within a slot, plus about 6 new trips) to set theta, so A does not offload early when departures will relieve it anyway.
```python
def policy(s):
    n_a = sum(s["instances_on"]["A"])
    going = 0
    for d in s["leaving"]:
        going += s["leaving"][d]["across"] + s["leaving"][d]["within_1"]
    # About 6 new trips per slot start hosted on A.
    proj = n_a - going + 6.0
    backlog = sum(s["backlog"])
    # Projected crowding sets how early we offload.
    theta = 0.5 + 0.06 * max(0.0, proj - 22.0)
    if backlog > 0:
        theta += 0.3
    theta = min(1.3, theta)
    # Final slots: migrating cannot pay back.
    if s["t"] > 0.96:
        theta = -1.0
    return [theta for _ in s["groups"]]
```
### r2c1 (score 1269.70): r1c3's load-adaptive theta, tilted per direction by the neighbour's free compute: wait longer before moving to a congested neighbour, and move a little sooner to a roomy one.
```python
def policy(s):
    n_a = sum(s["instances_on"]["A"])
    backlog = sum(s["backlog"])
    # Shared load-adaptive base, as in r1c3.
    base = 0.5 + 0.05 * max(0.0, n_a - 20.0)
    if backlog > 0:
        base += 0.3
    base = min(1.3, base)
    out = []
    for g in s["groups"]:
        free = s["free_crb"][g["direction"]]
        theta = base
        # Congested neighbour: wait, because it may serve the vehicle poorly.
        if free < 20:
            theta -= 0.3
        # Roomy neighbour: a slightly earlier move is cheap.
        elif free > 50:
            theta += 0.1
        # Final slots: migrating cannot pay back.
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```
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
### r2c0 (score 1264.66): Refine r1c3: ramp theta more smoothly with A's instance count, and let the backlog push theta up in proportion to its size instead of by a fixed step, so mild queuing gives a small push and heavy queuing a large one.
```python
def policy(s):
    n_a = sum(s["instances_on"]["A"])
    backlog = sum(s["backlog"])
    # Light load: wait (fewer forced re-migrations); heavy load: offload sooner.
    theta = 0.45 + 0.045 * max(0.0, n_a - 18.0)
    # Queued tasks on A: push earlier offloading in proportion to the queue.
    theta += min(0.45, 0.1 * backlog)
    theta = min(1.4, max(0.3, theta))
    # Final slots: migrating cannot pay back.
    if s["t"] > 0.96:
        theta = -1.0
    return [theta for _ in s["groups"]]
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
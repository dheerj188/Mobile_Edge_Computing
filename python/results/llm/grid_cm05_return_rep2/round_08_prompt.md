## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r7c2 | 7 | New idea: when a neighbour is nearly full (free < 12) and A is not over target, keep just-crossed service-1 and service-2 instances on A (theta -0.3) instead of squeezing them into the crowded neighbour, where they would get little compute; service 3 still moves since it fails the delay limit over a hop. | 1280.31 | +26.03 +/- 3.03 | 6.08 | 0.65 | 3.9 | 0.2 | 0.152 | 0.61 |
| r7c3 | 7 | Probe the strength of the remote-hold rule: hold just-crossed service-1 instances on A longer (theta -0.6) and from a smaller margin of spare capacity (excess <= -2, no queue), testing whether more turn-backs can be caught without starving A. | 1280.31 | +26.03 +/- 3.05 | 6.07 | 0.65 | 4.0 | 0.2 | 0.152 | 0.58 |
| r6c0 | 6 | Merge the two best refinements: r5c0's graded target (each queued task lowers it) and 0.3 floor when A is clearly under target, plus r5c2's rule that holds just-crossed service-1 instances on A (theta -0.3) when A has clear spare capacity and no queue. | 1279.74 | +25.45 +/- 2.98 | 6.08 | 0.65 | 3.9 | 0.2 | 0.152 | 0.62 |
| r6c2 | 6 | Extend the remote-hold idea by depth of spare capacity: when A is far under target with no queue, keep just-crossed service-1 and service-2 instances on A (theta -0.3), since they may turn back and A can afford the extra compute; service 3 always moves because its delay over 1 hop exceeds 0.5 s. | 1279.71 | +25.43 +/- 2.99 | 6.08 | 0.65 | 3.9 | 0.2 | 0.152 | 0.62 |
| r5c2 | 5 | New idea: when A clearly has spare capacity and no queue, keep just-crossed light service-1 instances on A a little longer (theta -0.3), since they tolerate the 1-hop penalty best and may turn back into A, avoiding a migration and a lost slot; otherwise use r4c0. | 1279.65 | +25.36 +/- 2.99 | 6.08 | 0.65 | 3.9 | 0.2 | 0.152 | 0.62 |
| r6c3 | 6 | Service-graded waiting under slack: when A is under target, light service-1 waits longest (0.2), service 2 at 0.4, and heavy service 3 moves a bit sooner (0.55) since it fails the delay limit over a hop; when A is over target, use r4c0's capacity-targeted base for all. | 1279.35 | +25.06 +/- 3.04 | 6.08 | 0.65 | 3.8 | 0.2 | 0.152 | 0.63 |
| r5c0 | 5 | Refine r4c0 by combining its free-compute tilt with r4c3's graded target (each queued task lowers the target) and r4c3's lower 0.3 floor when A is clearly under target. | 1279.31 | +25.03 +/- 2.97 | 6.08 | 0.65 | 3.8 | 0.2 | 0.152 | 0.63 |
| r4c0 | 4 | Combine the two best: r3c3's capacity targeting sets the base theta, so A sheds only as many instances as it needs to, and r3c0's free-compute tilt shifts each direction, waiting longer before moving to a congested neighbour and moving slightly sooner to a roomy one. | 1279.14 | +24.86 +/- 2.97 | 6.08 | 0.65 | 3.8 | 0.2 | 0.152 | 0.64 |
| r5c1 | 5 | r4c0's capacity-targeted base, but the per-direction tilt uses the neighbour's free compute per instance it already hosts for us, so a neighbour with little room per user is treated as congested even if its raw free count looks fine. | 1278.98 | +24.69 +/- 2.87 | 6.03 | 0.61 | 3.7 | 0.2 | 0.150 | 0.56 |
| r5c3 | 5 | Two-slot lookahead: if A's load two slots ahead (after the within-1 candidates leave anyway and 12 new trips arrive) is under target, treat the current excess leniently since relief is coming; also cap theta at 0.5 in the last few slots, where early moves have little time to pay back. | 1278.44 | +24.15 +/- 3.09 | 6.03 | 0.64 | 3.8 | 0.3 | 0.152 | 0.62 |
| r3c0 | 3 | Combine the two best ideas: r2c2's projected next-slot load sets the base theta, and each direction is tilted by its neighbour's free compute, waiting longer before moving to a congested neighbour and moving slightly sooner to a roomy one. | 1278.15 | +23.87 +/- 3.06 | 6.11 | 0.67 | 3.9 | 0.2 | 0.154 | 0.72 |
| r7c1 | 7 | r6c0 with a longer end-game: a migration costs a lost slot plus c_mig and needs about two slots of neighbour service to pay back, so stop all voluntary migrations in roughly the last three slots instead of only the last one. | 1278.06 | +23.77 +/- 3.31 | 5.93 | 0.64 | 4.2 | 0.3 | 0.151 | 0.53 |
| r4c3 | 4 | Reach-aware capacity targeting: r3c3's capacity targeting, but the target falls with the total queue length, the floor drops to 0.3 when A is clearly under target, and a mild free-compute tilt only delays moves towards nearly full neighbours (free < 15). | 1277.51 | +23.22 +/- 2.33 | 6.09 | 0.66 | 3.8 | 0.2 | 0.154 | 0.65 |
| r3c3 | 3 | Capacity targeting: estimate how many instances A must shed to reach a target load (lower when tasks are queued), then set theta just high enough to cover that excess, first from the within-1-slot candidates and then from the 1-2 slot ones, so A offloads only as many instances as it needs to. | 1276.65 | +22.36 +/- 2.14 | 6.09 | 0.66 | 3.8 | 0.2 | 0.155 | 0.67 |
| r4c2 | 4 | Direction-targeted shedding: compute A's excess load as in r3c3, then cover it from the roomiest neighbours first (their within-1-slot candidates get theta up to 1.0), while directions not needed for shedding wait at 0.35 to avoid forced re-migrations. | 1276.23 | +21.95 +/- 2.29 | 6.12 | 0.69 | 4.0 | 0.1 | 0.155 | 0.64 |
| r4c1 | 4 | Refine r3c0 with smooth responses: theta ramps with projected load from a 0.4 floor, the backlog push grows with the queue size (capped), and the neighbour tilt is linear in free compute (clipped to +/-0.3) instead of two hard steps. | 1276.11 | +21.82 +/- 2.73 | 6.08 | 0.65 | 3.8 | 0.2 | 0.154 | 0.68 |
| r2c2 | 2 | Use A's projected load for the next slot (instances on A minus those already across or leaving within a slot, plus about 6 new trips) to set theta, so A does not offload early when departures will relieve it anyway. | 1274.87 | +20.59 +/- 2.08 | 6.14 | 0.68 | 3.9 | 0.1 | 0.157 | 0.76 |
| r3c2 | 3 | Sharpen r2c2's response: use a lower floor (0.35) when A is lightly loaded, to cut forced re-migrations, and a steeper ramp above the knee, so offloading rises faster when A is truly crowded; the backlog push grows with the queue size. | 1274.74 | +20.46 +/- 2.67 | 6.08 | 0.64 | 3.8 | 0.2 | 0.154 | 0.65 |
| r7c0 | 7 | Parameter probe on r6c0 in the opposite direction from r6c1: lower the capacity target from 30 to 28, so A sheds slightly earlier and keeps more compute headroom for its own users; this tests whether the gain is still rising below 30. | 1273.08 | +18.80 +/- 3.08 | 6.17 | 0.72 | 4.2 | 0.2 | 0.159 | 0.75 |
| r3c1 | 3 | Refine r2c2 by measuring the projected load in compute demand instead of head count: weight each service's instances by its Gcycles relative to service 2, so a crowd of heavy service-3 users triggers earlier offloading than the same number of light users. | 1272.14 | +17.85 +/- 2.43 | 6.15 | 0.69 | 4.0 | 0.2 | 0.159 | 0.77 |
| r2c1 | 2 | r1c3's load-adaptive theta, tilted per direction by the neighbour's free compute: wait longer before moving to a congested neighbour, and move a little sooner to a roomy one. | 1269.70 | +15.41 +/- 3.42 | 6.16 | 0.70 | 4.0 | 0.2 | 0.159 | 0.79 |
| r6c1 | 6 | Parameter probe on r4c0: raise the capacity target from 30 to 33 instances (29 when queuing), so A keeps more instances and sheds fewer early, testing whether the current target is too conservative. | 1269.58 | +15.29 +/- 4.35 | 5.99 | 0.58 | 3.5 | 0.2 | 0.149 | 0.49 |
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
### r7c2 (score 1280.31): New idea: when a neighbour is nearly full (free < 12) and A is not over target, keep just-crossed service-1 and service-2 instances on A (theta -0.3) instead of squeezing them into the crowded neighbour, where they would get little compute; service 3 still moves since it fails the delay limit over a hop.
```python
def policy(s):
    n_a = sum(s["instances_on"]["A"])
    across = 0
    w1 = 0
    w12 = 0
    for g in s["groups"]:
        across += g["across"]
        w1 += g["within_1"]
        w12 += g["within_1_to_2"]
    proj = n_a - across + 6.0
    queued = sum(s["backlog"])
    target = 30.0 - min(6.0, 2.0 * queued)
    excess = proj - target
    if excess <= -4:
        base = 0.3
    elif excess <= 0:
        base = 0.4
    elif excess < w1:
        base = 0.4 + 0.6 * excess / max(1.0, w1)
    else:
        base = 1.0 + 0.3 * min(1.0, (excess - w1) / max(1.0, w12))
    spare = excess <= -4 and queued == 0
    out = []
    for g in s["groups"]:
        if s["t"] > 0.96:
            out.append(-1.0)
            continue
        free = s["free_crb"][g["direction"]]
        theta = base
        if free < 20:
            theta -= 0.3
        elif free > 50:
            theta += 0.1
        theta = max(0.0, theta)
        if spare and g["service"] == 1:
            theta = -0.3
        # Nearly full neighbour and A not over target: lighter users stay on A.
        if free < 12 and excess <= 0 and g["service"] < 3:
            theta = -0.3
        out.append(theta)
    return out
```
### r7c3 (score 1280.31): Probe the strength of the remote-hold rule: hold just-crossed service-1 instances on A longer (theta -0.6) and from a smaller margin of spare capacity (excess <= -2, no queue), testing whether more turn-backs can be caught without starving A.
```python
def policy(s):
    n_a = sum(s["instances_on"]["A"])
    across = 0
    w1 = 0
    w12 = 0
    for g in s["groups"]:
        across += g["across"]
        w1 += g["within_1"]
        w12 += g["within_1_to_2"]
    proj = n_a - across + 6.0
    queued = sum(s["backlog"])
    target = 30.0 - min(6.0, 2.0 * queued)
    excess = proj - target
    if excess <= -4:
        base = 0.3
    elif excess <= 0:
        base = 0.4
    elif excess < w1:
        base = 0.4 + 0.6 * excess / max(1.0, w1)
    else:
        base = 1.0 + 0.3 * min(1.0, (excess - w1) / max(1.0, w12))
    # Wider and longer hold of light users on A when it has some slack.
    spare = excess <= -2 and queued == 0
    out = []
    for g in s["groups"]:
        if s["t"] > 0.96:
            out.append(-1.0)
            continue
        free = s["free_crb"][g["direction"]]
        theta = base
        if free < 20:
            theta -= 0.3
        elif free > 50:
            theta += 0.1
        theta = max(0.0, theta)
        if spare and g["service"] == 1:
            theta = -0.6
        out.append(theta)
    return out
```
### r6c0 (score 1279.74): Merge the two best refinements: r5c0's graded target (each queued task lowers it) and 0.3 floor when A is clearly under target, plus r5c2's rule that holds just-crossed service-1 instances on A (theta -0.3) when A has clear spare capacity and no queue.
```python
def policy(s):
    n_a = sum(s["instances_on"]["A"])
    across = 0
    w1 = 0
    w12 = 0
    for g in s["groups"]:
        across += g["across"]
        w1 += g["within_1"]
        w12 += g["within_1_to_2"]
    # Projected load: already-across instances leave, about 6 new trips arrive.
    proj = n_a - across + 6.0
    queued = sum(s["backlog"])
    # Each queued task lowers the load A should carry.
    target = 30.0 - min(6.0, 2.0 * queued)
    excess = proj - target
    if excess <= -4:
        base = 0.3
    elif excess <= 0:
        base = 0.4
    elif excess < w1:
        base = 0.4 + 0.6 * excess / max(1.0, w1)
    else:
        base = 1.0 + 0.3 * min(1.0, (excess - w1) / max(1.0, w12))
    # Clear spare compute on A: light users can be served remotely for a while.
    spare = excess <= -4 and queued == 0
    out = []
    for g in s["groups"]:
        if s["t"] > 0.96:
            out.append(-1.0)
            continue
        free = s["free_crb"][g["direction"]]
        theta = base
        if free < 20:
            theta -= 0.3
        elif free > 50:
            theta += 0.1
        theta = max(0.0, theta)
        if spare and g["service"] == 1:
            theta = -0.3
        out.append(theta)
    return out
```
### r6c2 (score 1279.71): Extend the remote-hold idea by depth of spare capacity: when A is far under target with no queue, keep just-crossed service-1 and service-2 instances on A (theta -0.3), since they may turn back and A can afford the extra compute; service 3 always moves because its delay over 1 hop exceeds 0.5 s.
```python
def policy(s):
    n_a = sum(s["instances_on"]["A"])
    across = 0
    w1 = 0
    w12 = 0
    for g in s["groups"]:
        across += g["across"]
        w1 += g["within_1"]
        w12 += g["within_1_to_2"]
    proj = n_a - across + 6.0
    queued = sum(s["backlog"])
    target = 30.0
    if queued > 0:
        target = 26.0
    excess = proj - target
    if excess <= 0:
        base = 0.4
    elif excess < w1:
        base = 0.4 + 0.6 * excess / max(1.0, w1)
    else:
        base = 1.0 + 0.3 * min(1.0, (excess - w1) / max(1.0, w12))
    out = []
    for g in s["groups"]:
        if s["t"] > 0.96:
            out.append(-1.0)
            continue
        free = s["free_crb"][g["direction"]]
        theta = base
        if free < 20:
            theta -= 0.3
        elif free > 50:
            theta += 0.1
        theta = max(0.0, theta)
        if queued == 0:
            # Light users tolerate the hop: hold when A has some slack.
            if g["service"] == 1 and excess <= -4:
                theta = -0.3
            # Medium users: hold only when A has a lot of slack.
            if g["service"] == 2 and excess <= -8:
                theta = -0.3
        out.append(theta)
    return out
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
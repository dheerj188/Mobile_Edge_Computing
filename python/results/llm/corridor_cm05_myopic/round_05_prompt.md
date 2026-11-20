## Results so far (12 training episodes; score = mean one-slot reward on the rule's states; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r4c3 | 4 | Graded version of the demand-weighted rule: service 3's threshold rises with the Mb/Gcycle pressure under RSUs 1-5. It is 0.5 at moderate excess, so only the users closest to the edge are shed, and 1.0 at high excess. | 45.43 | +4.79 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.82 |
| r4c1 | 4 | Different signal: candidates sit under RSUs 4-5, so if bandwidth contention is local to those cells, shed service-3 near-edge users when the upload demand (Mb) under RSUs 4-5 is well above typical. | 45.36 | +4.71 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.87 |
| r4c2 | 4 | Per-service bottleneck: shed service 3 when its own queue or the total load on A is high, and also shed service 2 users closest to the edge (theta 0.0) only when its queue is long and A is extremely loaded. | 45.36 | +4.71 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.90 |
| r2c0 | 2 | Shed service 3 harder only under stronger congestion: near-edge heavy users (theta 1.0) are migrated when A hosts more than 36 instances or has more than 6 queued tasks, since freeing 8 Mb / 0.8 Gcycles helps several marginal users in this slot; otherwise never migrate. | 45.36 | +4.71 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.90 |
| r3c1 | 3 | Use a demand-weighted load on A (upload Mb plus compute per vehicle under RSUs 1-5) instead of raw counts, and shed service-3 near-edge users only when this load is well above typical. | 45.35 | +4.71 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.86 |
| r4c0 | 4 | Tighter refinement of the best rule: migrate near-edge service-3 users only at higher congestion (A hosts more than 38 instances or more than 8 queued tasks), because at milder load the lost slot plus c_mig seems to cancel the relief. | 45.35 | +4.70 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.93 |
| r1c2 | 1 | Keep instances on A by default, but when A is congested let service 3 (heaviest, 8 Mb / 0.8 Gcycles) migrate near the edge, which frees A's bandwidth and compute for the remaining users in this slot. | 45.35 | +4.70 +/- 0.12 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.89 |
| r3c0 | 3 | Two-tier refinement of the best rule: shed near-edge service-3 users (theta 1.0) under strong congestion (A hosts more than 36 instances or more than 6 queued tasks), shed all service-3 candidates (theta 2.0) under extreme congestion, and never migrate otherwise. | 45.35 | +4.70 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.87 |
| r2c1 | 2 | Make service 3's threshold a continuous function of A's load (instances hosted beyond 32 push it from -1 up to 2), so heavy near-edge users are shed in proportion to congestion while light services are never migrated. | 45.33 | +4.69 +/- 0.12 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.83 |
| r3c2 | 3 | Shed by service mix: when service-3 instances crowd A (more than 12 hosted) and A is busy, migrate their near-edge users, because they dominate the bandwidth share; never migrate lighter services. | 45.33 | +4.69 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.90 |
| r2c2 | 2 | Shed per service using that service's own backlog: a service whose queue on A is building (backlog[k] >= 2) gets near-edge migrations (theta 0.5 for service 3, 0.0 for service 2), relieving the bottleneck it causes; service 1 is never migrated because its small load cannot repay c_mig plus a lost slot. | 45.33 | +4.68 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.96 |
| r3c3 | 3 | Different idea: also shed service 2 under extreme congestion, only for candidates closest to the edge (theta 0.3), while service 3 follows the best rule; this tests whether medium users help when A is very overloaded. | 45.31 | +4.67 +/- 0.12 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.87 |
| const_0.0 | 0 | constant threshold 0.0 | 45.31 | +4.66 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 0.00 |
| r1c0 | 1 | Never migrate (theta -1 for every service): on the rule's states almost every candidate is still before 5 km, so a migration only costs c_mig plus a lost slot of utility without removing any backhaul penalty. | 45.31 | +4.66 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -1.00 |
| r1c1 | 1 | Refine the best constant downward to -0.5, still migrating instances clearly past the edge (they pay the +0.1 s backhaul and use A's compute) but none before it. | 45.31 | +4.66 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.50 |
| r2c3 | 2 | Use the actual number of vehicles under A's RSUs as the congestion signal: when more than 34 vehicles share A's bandwidth, shed service 3 near-edge users (theta 0.5) and, above 38, also service 2; otherwise keep everyone on A. | 45.29 | +4.64 +/- 0.12 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.85 |
| r1c3 | 1 | Scale a single threshold with A's load: never migrate when A has spare capacity, and allow migration of near-edge instances only in proportion to how overloaded A is. | 45.23 | +4.59 +/- 0.13 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.73 |
| const_0.5 | 0 | constant threshold 0.5 | 43.36 | +2.72 +/- 0.06 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 0.50 |
| rule | 0 | constant threshold 1.0 | 40.64 | +0.00 +/- 0.00 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 1.00 |
| const_1.5 | 0 | constant threshold 1.5 | 37.94 | -2.71 +/- 0.05 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 34.93 | -5.71 +/- 0.10 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 2.00 |

## Code of the best 4
### r4c3 (score 45.43): Graded version of the demand-weighted rule: service 3's threshold rises with the Mb/Gcycle pressure under RSUs 1-5. It is 0.5 at moderate excess, so only the users closest to the edge are shed, and 1.0 at high excess.
```python
def policy(s):
    mb = [4.0, 6.0, 8.0]
    gc = [0.5, 0.6, 0.8]
    load_mb = 0.0
    load_gc = 0.0
    for r in range(5):
        for k in range(3):
            load_mb += mb[k] * s['vehicles_rsu'][r][k]
            load_gc += gc[k] * s['vehicles_rsu'][r][k]
    # Normalise by typical load (about 186 Mb and 19.5 Gcycles), plus queued work.
    pressure = max(load_mb / 186.0, load_gc / 19.5) + sum(s['backlog']) / 20.0
    if pressure > 1.2:
        th3 = 1.0
    elif pressure > 1.08:
        th3 = 0.5
    else:
        th3 = -1.0
    out = []
    for g in s['groups']:
        out.append(th3 if g['service'] == 3 else -1.0)
    return out
```
### r4c1 (score 45.36): Different signal: candidates sit under RSUs 4-5, so if bandwidth contention is local to those cells, shed service-3 near-edge users when the upload demand (Mb) under RSUs 4-5 is well above typical.
```python
def policy(s):
    mb = [4.0, 6.0, 8.0]
    local = 0.0
    for r in [3, 4]:
        for k in range(3):
            local += mb[k] * s['vehicles_rsu'][r][k]
    # Typical cell holds about 6 vehicles at about 6 Mb each, so two cells hold about 72 Mb.
    crowded = local > 95.0 or sum(s['backlog']) > 8
    out = []
    for g in s['groups']:
        if g['service'] == 3 and crowded:
            out.append(1.0)
        else:
            out.append(-1.0)
    return out
```
### r4c2 (score 45.36): Per-service bottleneck: shed service 3 when its own queue or the total load on A is high, and also shed service 2 users closest to the edge (theta 0.0) only when its queue is long and A is extremely loaded.
```python
def policy(s):
    on_a = sum(s['instances_on']['A'])
    b = s['backlog']
    out = []
    for g in s['groups']:
        k = g['service']
        if k == 3 and (b[2] >= 3 or on_a > 36):
            out.append(1.0)  # heavy users drive the queue; freeing one helps several others
        elif k == 2 and b[1] >= 4 and on_a > 40:
            out.append(0.0)  # medium users are shed only under extreme load
        else:
            out.append(-1.0)
    return out
```
### r2c0 (score 45.36): Shed service 3 harder only under stronger congestion: near-edge heavy users (theta 1.0) are migrated when A hosts more than 36 instances or has more than 6 queued tasks, since freeing 8 Mb / 0.8 Gcycles helps several marginal users in this slot; otherwise never migrate.
```python
def policy(s):
    on_a = sum(s['instances_on']['A'])
    backlog = sum(s['backlog'])
    # Strong congestion: shedding a heavy user can pull several others under 0.35-0.5 s.
    heavy = on_a > 36 or backlog > 6
    out = []
    for g in s['groups']:
        if g['service'] == 3 and heavy:
            out.append(1.0)
        else:
            out.append(-1.0)  # migration costs c_mig plus the user's utility this slot
    return out
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
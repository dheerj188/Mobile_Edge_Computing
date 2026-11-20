## Results so far (12 training episodes; score = mean one-slot reward on the rule's states; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r2c0 | 2 | Shed service 3 harder only under stronger congestion: near-edge heavy users (theta 1.0) are migrated when A hosts more than 36 instances or has more than 6 queued tasks, since freeing 8 Mb / 0.8 Gcycles helps several marginal users in this slot; otherwise never migrate. | 45.36 | +4.71 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.90 |
| r1c2 | 1 | Keep instances on A by default, but when A is congested let service 3 (heaviest, 8 Mb / 0.8 Gcycles) migrate near the edge, which frees A's bandwidth and compute for the remaining users in this slot. | 45.35 | +4.70 +/- 0.12 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.89 |
| r2c1 | 2 | Make service 3's threshold a continuous function of A's load (instances hosted beyond 32 push it from -1 up to 2), so heavy near-edge users are shed in proportion to congestion while light services are never migrated. | 45.33 | +4.69 +/- 0.12 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.83 |
| r2c2 | 2 | Shed per service using that service's own backlog: a service whose queue on A is building (backlog[k] >= 2) gets near-edge migrations (theta 0.5 for service 3, 0.0 for service 2), relieving the bottleneck it causes; service 1 is never migrated because its small load cannot repay c_mig plus a lost slot. | 45.33 | +4.68 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | -0.96 |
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
### r2c1 (score 45.33): Make service 3's threshold a continuous function of A's load (instances hosted beyond 32 push it from -1 up to 2), so heavy near-edge users are shed in proportion to congestion while light services are never migrated.
```python
def policy(s):
    on_a = sum(s['instances_on']['A'])
    backlog = sum(s['backlog'])
    # Load excess above a typical 31-32 instances, plus queued work as extra pressure.
    excess = (on_a - 32) / 3.0 + backlog / 6.0
    th3 = max(-1.0, min(2.0, -1.0 + excess))
    out = []
    for g in s['groups']:
        out.append(th3 if g['service'] == 3 else -1.0)
    return out
```
### r2c2 (score 45.33): Shed per service using that service's own backlog: a service whose queue on A is building (backlog[k] >= 2) gets near-edge migrations (theta 0.5 for service 3, 0.0 for service 2), relieving the bottleneck it causes; service 1 is never migrated because its small load cannot repay c_mig plus a lost slot.
```python
def policy(s):
    out = []
    for g in s['groups']:
        k = g['service']
        q = s['backlog'][k - 1]
        if k == 3 and q >= 2:
            out.append(0.5)   # heavy users queued: shed those about to leave
        elif k == 2 and q >= 3:
            out.append(0.0)   # medium users only when their queue is clearly building
        else:
            out.append(-1.0)
    return out
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
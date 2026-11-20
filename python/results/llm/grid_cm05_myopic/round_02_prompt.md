## Results so far (12 training episodes; score = mean one-slot reward on the rule's states; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r1c0 | 1 | Never migrate vehicles that are still inside A, and only migrate across-vehicles that crossed more than one slot ago (minimum threshold). This tests whether even the cheapest migrations cost more in the one-slot reward than they free up. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r1c1 | 1 | Halfway between 0 and -1: migrate across-vehicles only once they are at least half a slot past the edge, avoiding the downtime and c_mig cost for the ones that just crossed. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.50 |
| r1c3 | 1 | Set the threshold by A's load. When A is crowded or has a backlog, freeing A's compute by migrating across-vehicles pays off (theta 0). Otherwise keep the remote instances on A (theta -1). | 49.13 | +4.18 +/- 0.31 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.51 |
| r1c2 | 1 | Set the threshold by service. Heavy service 3 and medium service 2 almost surely miss the delay deadline when served remotely and use a lot of A's compute, so migrate them as soon as they cross (theta 0). Light service 1 may still get utility remotely, so it waits (theta -1). | 49.11 | +4.17 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.33 |
| const_0.0 | 0 | constant threshold 0.0 | 49.09 | +4.15 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 0.00 |
| const_0.5 | 0 | constant threshold 0.5 | 47.98 | +3.04 +/- 0.18 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 0.50 |
| rule | 0 | constant threshold 1.0 | 44.94 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| const_1.5 | 0 | constant threshold 1.5 | 41.77 | -3.17 +/- 0.11 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 38.73 | -6.21 +/- 0.10 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 2.00 |

## Code of the best 4
### r1c0 (score 49.15): Never migrate vehicles that are still inside A, and only migrate across-vehicles that crossed more than one slot ago (minimum threshold). This tests whether even the cheapest migrations cost more in the one-slot reward than they free up.
```python
def policy(s):
    # Lowest allowed threshold: only migrate instances whose vehicle crossed more than 1 slot ago.
    return [-1.0 for g in s['groups']]
```
### r1c1 (score 49.15): Halfway between 0 and -1: migrate across-vehicles only once they are at least half a slot past the edge, avoiding the downtime and c_mig cost for the ones that just crossed.
```python
def policy(s):
    # Only migrate vehicles at least half a slot past the edge.
    return [-0.5 for g in s['groups']]
```
### r1c3 (score 49.13): Set the threshold by A's load. When A is crowded or has a backlog, freeing A's compute by migrating across-vehicles pays off (theta 0). Otherwise keep the remote instances on A (theta -1).
```python
def policy(s):
    # Measure how loaded A is: vehicles under A's RSUs plus queued tasks.
    n_a = sum(sum(r) for r in s['vehicles_A_rsu'])
    backlog = sum(s['backlog'])
    busy = n_a >= 31 or backlog > 0
    theta = 0.0 if busy else -1.0
    return [theta for g in s['groups']]
```
### r1c2 (score 49.11): Set the threshold by service. Heavy service 3 and medium service 2 almost surely miss the delay deadline when served remotely and use a lot of A's compute, so migrate them as soon as they cross (theta 0). Light service 1 may still get utility remotely, so it waits (theta -1).
```python
def policy(s):
    out = []
    for g in s['groups']:
        # Light service 1 may still meet the deadline over 1 hop: keep it on A longer.
        if g['service'] == 1:
            out.append(-1.0)
        else:
            # Heavier services lose utility remotely and hog A's compute: migrate once across.
            out.append(0.0)
    return out
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
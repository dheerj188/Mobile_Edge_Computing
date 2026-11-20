## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r1c2 | 1 | A-load-adaptive threshold: when more vehicles than usual (about 31) are under A, migrate earlier to free A's bandwidth and compute; when fewer, keep instances on A longer. | 1173.62 | +47.33 +/- 3.84 | 4.86 | 0.00 | 0.0 | 2.3 | 0.198 | 0.46 |
| const_0.5 | 0 | constant threshold 0.5 | 1166.56 | +40.27 +/- 2.43 | 4.85 | 0.00 | 0.0 | 2.7 | 0.200 | 0.50 |
| r1c3 | 1 | B-capacity-aware threshold: use 0.5 normally, but drop to 0.1 when B has little free compute, so instances reach a congested B as late as possible. | 1166.56 | +40.27 +/- 2.43 | 4.85 | 0.00 | 0.0 | 2.7 | 0.200 | 0.50 |
| r1c1 | 1 | Backlog-adaptive threshold: stay near 0.25 when A's queue is empty and move toward 1.0 as A's backlog grows, since early migration relieves A. | 1164.45 | +38.16 +/- 5.29 | 4.84 | 0.00 | 0.0 | 2.7 | 0.198 | 0.35 |
| r1c0 | 1 | Refine the best constant by setting the threshold per service: the heavy service 3 (8 Mb, 0.8 Gc) burdens A most, so it migrates earlier, while the light service 1 stays on A longer. | 1164.41 | +38.12 +/- 2.60 | 4.84 | 0.00 | 0.0 | 2.7 | 0.202 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1154.91 | +28.62 +/- 7.69 | 4.77 | 0.00 | 0.0 | 6.2 | 0.205 | 0.00 |
| rule | 0 | constant threshold 1.0 | 1126.29 | +0.00 +/- 0.00 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 1.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1090.52 | -35.77 +/- 4.07 | 4.96 | 0.00 | 2.4 | 0.5 | 0.246 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1021.79 | -104.50 +/- 7.58 | 5.02 | 0.00 | 4.8 | 0.2 | 0.283 | 2.00 |

## Code of the best 4
### r1c2 (score 1173.62): A-load-adaptive threshold: when more vehicles than usual (about 31) are under A, migrate earlier to free A's bandwidth and compute; when fewer, keep instances on A longer.
```python
def policy(s):
    # vehicles currently in A's zone (RSUs 1-5)
    n_a = sum(sum(r) for r in s['vehicles_rsu'][:5])
    # 0.5 at typical load, plus 0.05 per extra vehicle, clipped to [0, 1]
    theta = min(1.0, max(0.0, 0.5 + 0.05 * (n_a - 31)))
    return [theta for _ in s['groups']]
```
### const_0.5 (score 1166.56): constant threshold 0.5
```python
def policy(s):
    return [0.5 for _ in s['groups']]
```
### r1c3 (score 1166.56): B-capacity-aware threshold: use 0.5 normally, but drop to 0.1 when B has little free compute, so instances reach a congested B as late as possible.
```python
def policy(s):
    # if B is congested, wait until the vehicle is essentially at the edge
    theta = 0.5 if s['free_crb_B'] >= 40 else 0.1
    return [theta for _ in s['groups']]
```
### r1c1 (score 1164.45): Backlog-adaptive threshold: stay near 0.25 when A's queue is empty and move toward 1.0 as A's backlog grows, since early migration relieves A.
```python
def policy(s):
    # total tasks queued on A (about 2.7 on average under theta 0.5)
    b = sum(s['backlog'])
    # theta rises with congestion on A, clipped to the useful range [0.25, 1.0]
    theta = min(1.0, max(0.25, 0.25 + 0.1 * b))
    return [theta for _ in s['groups']]
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
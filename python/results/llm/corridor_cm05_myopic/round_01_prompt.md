## Results so far (12 training episodes; score = mean one-slot reward on the rule's states; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| const_0.0 | 0 | constant threshold 0.0 | 45.31 | +4.66 +/- 0.11 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 0.00 |
| const_0.5 | 0 | constant threshold 0.5 | 43.36 | +2.72 +/- 0.06 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 0.50 |
| rule | 0 | constant threshold 1.0 | 40.64 | +0.00 +/- 0.00 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 1.00 |
| const_1.5 | 0 | constant threshold 1.5 | 37.94 | -2.71 +/- 0.05 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 34.93 | -5.71 +/- 0.10 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 2.00 |

## Code of the best 4
### const_0.0 (score 45.31): constant threshold 0.0
```python
def policy(s):
    return [0.0 for _ in s['groups']]
```
### const_0.5 (score 43.36): constant threshold 0.5
```python
def policy(s):
    return [0.5 for _ in s['groups']]
```
### rule (score 40.64): constant threshold 1.0
```python
def policy(s):
    # The best fixed rule: migrate an instance once its vehicle is less than 1 slot from the edge.
    return [1.0 for _ in s["groups"]]
```
### const_1.5 (score 37.94): constant threshold 1.5
```python
def policy(s):
    return [1.5 for _ in s['groups']]
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
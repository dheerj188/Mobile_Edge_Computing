## Results so far (12 training episodes; score = mean one-slot reward on the rule's states; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| const_0.0 | 0 | constant threshold 0.0 | 49.09 | +4.15 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 0.00 |
| const_0.5 | 0 | constant threshold 0.5 | 47.98 | +3.04 +/- 0.18 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 0.50 |
| rule | 0 | constant threshold 1.0 | 44.94 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| const_1.5 | 0 | constant threshold 1.5 | 41.77 | -3.17 +/- 0.11 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 38.73 | -6.21 +/- 0.10 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 2.00 |

## Code of the best 4
### const_0.0 (score 49.09): constant threshold 0.0
```python
def policy(s):
    return [0.0 for _ in s['groups']]
```
### const_0.5 (score 47.98): constant threshold 0.5
```python
def policy(s):
    return [0.5 for _ in s['groups']]
```
### rule (score 44.94): constant threshold 1.0
```python
def policy(s):
    # The best fixed rule: migrate an instance once its vehicle is less than 1 slot from the edge.
    return [1.0 for _ in s["groups"]]
```
### const_1.5 (score 41.77): constant threshold 1.5
```python
def policy(s):
    return [1.5 for _ in s['groups']]
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
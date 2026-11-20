## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| const_0.5 | 0 | constant threshold 0.5 | 1166.56 | +40.27 +/- 2.43 | 4.85 | 0.00 | 0.0 | 2.7 | 0.200 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1154.91 | +28.62 +/- 7.69 | 4.77 | 0.00 | 0.0 | 6.2 | 0.205 | 0.00 |
| rule | 0 | constant threshold 1.0 | 1126.29 | +0.00 +/- 0.00 | 4.90 | 0.00 | 0.0 | 2.0 | 0.222 | 1.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1090.52 | -35.77 +/- 4.07 | 4.96 | 0.00 | 2.4 | 0.5 | 0.246 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1021.79 | -104.50 +/- 7.58 | 5.02 | 0.00 | 4.8 | 0.2 | 0.283 | 2.00 |

## Code of the best 4
### const_0.5 (score 1166.56): constant threshold 0.5
```python
def policy(s):
    return [0.5 for _ in s['groups']]
```
### const_0.0 (score 1154.91): constant threshold 0.0
```python
def policy(s):
    return [0.0 for _ in s['groups']]
```
### rule (score 1126.29): constant threshold 1.0
```python
def policy(s):
    # The best fixed rule: migrate an instance once its vehicle is less than 1 slot from the edge.
    return [1.0 for _ in s["groups"]]
```
### const_1.5 (score 1090.52): constant threshold 1.5
```python
def policy(s):
    return [1.5 for _ in s['groups']]
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
## Results so far (score = true discounted return of the trained policy on the validation episodes)
| id | round | idea | score | per seed | vs no shaping | curve (episode 0 -> end) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | shaping mean / std / mean abs (true r per step) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_shaping | 0 | plain TD3 (Phi = 0) | 1184.8 | 1176, 1194 | +0.0 | 1251 -> 1170 -> 1175 -> 1182 -> 1185 | 6.42 | 1.08 | 10.3 | 0.1 | 0.189 | - |

## Code of the best 4 potentials

Propose 4 new potentials. Make them different from each other and from what has been tried: refine the best, and also test at least one different idea.
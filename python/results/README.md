# Results

Copies of the files behind the reported numbers (`runs/` is not tracked by git). Each training run keeps
`history.json` (evaluation curve and settings) and `actor.pt` (the final policy network), so every reported
policy can be re-scored exactly. `paired.json` files hold per-episode returns of final policies and of the
rule they are compared with, on the 20 test episodes (seeds 1000-1019).

| Folder | What |
|---|---|
| `feasibility/` | First corridor study: baselines, sweeps, full-control TD3 |
| `grid/` | 2D grid: baselines, sweeps, full-control TD3, `snapshot.png` |
| `hybrid/` | Hybrid TD3 with fraction actions (corridor and grid), threshold-rule tables |
| `hybrid_gobs/` | Grid hybrid with per-group observations (fraction actions) |
| `hybrid_thr/` | Hybrid TD3 with threshold actions (corridor and grid) |
| `llm/` | LLM policy searches: every prompt, proposal, candidate score and API call |

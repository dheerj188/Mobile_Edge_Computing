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
| `diagnosis/` | Part 1 of the proposal: open-loop DDPG diagnosis (`diagnose_open_loop.py`) |
| `llm_rl/` | LLM-proposed policies and reward shaping used to anchor and shape TD3 |
| `proposal/` | The proposal's closed-loop experiments, 10 seeds each (`run_proposal_experiments.py`, `run_proposal_baselines.sh`, `generalise.py`, `proposal_tables.py`): `runs_final.json` (final evaluation and curve of all 290 runs), `baselines_*.json` (rules and oracle per setting), `rl_vs_baselines.md` (paired CIs over the 20 test episodes), `generalisation.json` (main-setting policies scored in every sweep setting) |

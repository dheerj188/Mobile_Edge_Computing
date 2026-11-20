# Python port

A PyTorch port of the Julia code in `../Code`. It reads the same time series in `../Code/time_series_data`.

| Julia (`Code/`) | Python (`python/`) |
|---|---|
| `constants_and_utils.jl` | `mec/constants.py` |
| `environment.jl` | `mec/env.py` |
| `environment_dqn.jl` | `mec/env_dqn.py` |
| `buffer.jl` | `mec/buffer.py` |
| `ddpg.jl` / `dqn.jl` | `mec/ddpg.py` / `mec/dqn.py` |
| `training.jl` / `testing.jl` | `train_ddpg.py` / `test_ddpg.py` |
| `training_dqn.jl` / `testing_dqn.jl` | `train_dqn.py` / `test_dqn.py` |
| `time_series_gen.jl` (Pluto) | `time_series_gen.py` |
| `time_series_gen/gen_series.py` | `gen_series.py` (pyDOE replaced by an equivalent LHS) |

## Setup

```sh
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
# or: python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Usage

```sh
.venv/bin/python train_ddpg.py --episodes 5000 --seed 2 --out runs/ddpg
.venv/bin/python test_ddpg.py  --actor runs/ddpg/actor_params/actor_3001.pt
.venv/bin/python train_dqn.py  --episodes 2000 --out runs/dqn
.venv/bin/python test_dqn.py   --q runs/dqn/dqn_params/2000.pt

# data: base simulation, then LHS noise -> <name>_train.json / <name>_test.json
.venv/bin/python time_series_gen.py base_series_7.json --inject 7
.venv/bin/python gen_series.py base_series_7.json noised_series_7
```

`--train/--test` take a file name in `Code/time_series_data` or a path. Checkpoints from the Julia
code can be evaluated too: export them with
`julia --project=../Code tools/export_julia_weights.jl actor_3001.jld2 actor_3001.json` and pass the `.json`.

## Fidelity

The port aims to give the same numbers as the Julia code, not to fix it:

- Flux `Dense` init (Glorot-uniform, zero bias), `Flux.normalize` (= L2 normalisation), Float32 actor
  outputs vs Float64 noised actions (this decides the `floor`s in `snapshot`), and Julia's stable sort
  for picking migrations are all reproduced.
- `pytest` checks that Julia-trained checkpoints give the same returns and test metrics as the Julia
  code printed (to ~1e-15). A single DDPG `learn` step from identical weights and batch matches Flux to ~3e-7.

Quirks of the original that are kept on purpose (change them only knowingly, results will move):

- `transmit_rate`: noise power is `N0 * W * 180e3` (bandwidth counted twice).
- `testing*.jl`: per-slot delays are pushed onto `zeros(40)`, so `service_dels` is averaged over 80
  entries, half of them zero; `allocs` uses `> 1` users and the first user's CRB.
- `dqn.jl` `learn!`: the greedy next action is chosen from `s`, not `s′`.
- The critic / Q network ends in `relu`. Roughly 40% of initialisations (in Julia and here alike)
  give a critic that is 0 on every state, so the actor never gets a gradient and the run stays flat.
  Try another `--seed` if the eval returns never change.
- DQN states are raw counts (not normalised), which saturates `tanh`; tiny gradients then sit in Adam's
  ϵ regime, so DQN runs are not bit-reproducible across implementations even from the same weights.

## Closed-loop environment (CSCE 642 project)

Everything above is the open-loop benchmark of the capstone: the state is replayed from a file and the
action never changes it. `mec/closed_loop.py` is the sequential MDP of the course proposal (Section 4.3),
a Gymnasium environment in which the action does change the next state.

| File | What it is |
|---|---|
| `mec/closed_loop.py` | `ClosedLoopEnv` and its `Config` |
| `mec/baselines.py` | heuristics (`uniform`, `proportional`, `triage` splits; `never`, `late`, `edge`, `all` migration rules) and the per-slot CMA-ES oracle |
| `mec/td3.py`, `train_td3.py` | TD3 with softmax action heads; `--gamma 0` is the myopic learner |
| `eval_baselines.py` | evaluates the baselines, with sweeps over any `Config` field |
| `tests/test_closed_loop.py` | API, determinism, bookkeeping, and agreement with the capstone reward |

```sh
.venv/bin/python -m pytest
.venv/bin/python eval_baselines.py                               # every baseline, default environment
.venv/bin/python eval_baselines.py --sweep c_mig 0 0.2 0.5 1     # one table per migration cost
.venv/bin/python train_td3.py --gamma 0.98 --seed 0 --out runs/td3/g98_s0
.venv/bin/python train_td3.py --gamma 0 --seed 0 --env c_mig=0.5 --out runs/td3/g0_s0_cm05
```

### The model

Two servers on a 10 km one-way road. Server A (RSUs 1-5) is the agent's. Server B (RSUs 6-10) is the next
server and follows a fixed rule. Vehicles enter in the first km and leave at 10 km. The radio and compute
model, the three services and the utility are the capstone's: with `c_backlog=0`, no migration and nobody
on B, the reward is equal to `mec.env.reward` (tested).

- **Placement.** Each vehicle's service instance is hosted on A or B and stays there until it is migrated
  A to B. A vehicle served by the other zone's server pays `backhaul` seconds of extra delay, and an
  instance left on A keeps using A's CRBs after its vehicle has driven into B's zone.
- **Migration.** The action gives a fraction per service. That fraction of the candidates (instances on A
  whose vehicle is less than `mig_window` slots from the edge of A's coverage, closest first) is moved.
  A migrating instance gets no service in that slot, costs `c_mig`, and uses B's CRBs from the next slot.
- **Backlog.** A task that gets no CRB is queued, per service. Queued tasks are cleared first, one CRB
  each, before that service's current users get compute: `q' = max(0, q + users - CRBs)`, up to `q_max`.
- **Reward.** Sum of the utilities of all vehicles on the road, minus `c_mig` per migration, minus
  `c_backlog` per queued task (the queue after the action).
- **Observation (43).** Vehicles per RSU and service in both zones (30), instances hosted per server and
  service (6), backlog (3), A's instances leaving within 1 and 2 slots (2), B's free CRBs (1), time (1).
- **Action (21).** A BRB split per RSU of A (5 x 3), a CRB split (3), a migration fraction per service (3).

### Choices that the proposal leaves open, or that differ from it

- **Arrival rate.** The default is 5, not 7. A Poisson rate of 7 keeps about 44 vehicles under each server;
  the capstone's `noised_series_7` holds 30.6 on average, because the noise step floors every cell. Rate 5
  gives about 31. Rates 3.5 and 6.5 match the loads of the capstone's series 5 and 9.
- **Observation scaling.** Each feature is divided by a fixed typical size. The proposal says L2-normalised,
  but that removes the total load from the observation.
- **Server B's rule** (`b_rule`). `triage`: BRBs by users x data size, CRBs by an exhaustive search for the
  best split of the slot. `proportional` is the capstone heuristic; under load it gives every user too
  little, so the agent learns to avoid B rather than to time migrations.
- **B's own load** is an AR(1) process around 20 CRBs (`bg_*`). The agent sees what is left.
- **Migration counts** are `round(fraction x candidates)`, not `floor`, so that a fraction near 1 moves all.
- **The end of an episode is terminal** (the time is part of the observation), not a time-limit truncation.
- **Migration uses no bandwidth.** `c_mig` and the lost slot stand for the whole cost.
- **Backlog exists on A only.** B's unserved users are violations but do not queue.

## 2D street grid (`mec/grid.py`)

A generalisation of the corridor. The corridor stays the main testbed; the grid asks what changes when a
vehicle can leave A in four directions and the next server is uncertain.

![grid](runs/grid/snapshot.png) (`plot_grid.py` draws it)

| File | What it is |
|---|---|
| `mec/grid.py` | `GridEnv`, `GridConfig`, the street graph (`Streets`) |
| `mec/slot.py` | the slot maths for any number of RSUs, servers and migration groups; a test shows it gives exactly the corridor's numbers |
| `tests/test_grid.py` | street rules, routes, predicted exits, migrations, the reward recomputed user by user |
| `plot_grid.py` | one picture of a slot |

```sh
.venv/bin/python eval_baselines.py --grid                                 # every baseline
.venv/bin/python eval_baselines.py --grid --sweep route_aware 0 1
.venv/bin/python train_td3.py --grid --gamma 0.98 --env c_mig=0.5 --out runs/grid/td3_g98_s0
```

### The model

- **Map.** Five 5 km x 5 km zones in a plus: A (the agent) in the middle, N, E, S, W around it. Each zone
  has its own server and 2 x 2 RSU cells. Streets run every 1.25 km, offset so that zone edges are crossed
  mid-block. 80 intersections, 136 blocks.
- **Constraints on movement.**
  - *One-way streets*, alternating direction; a vehicle turns only at intersections and never reverses.
  - *Fixed destinations.* A trip starts at a random intersection of A. Its exit side is drawn from
    `exit_weights`, then an exit gate on that side (an intersection where a street leaves the map). The
    vehicle follows one shortest route, fixed when the trip starts, and leaves on arrival.
  - *Road capacity.* At most `block_capacity` of our vehicles per block. A vehicle waits at the
    intersection while its next block is full; vehicles further along move first. A trip whose first block
    is full does not start.
  - Capstone speeds (24-40 km/h, at most one intersection per slot); trips older than `max_trip_slots` end.
- **Servers.** Backhaul costs `backhaul` seconds per zone hop (A to a neighbour 1, neighbour to neighbour 2).
  Neighbours split BRBs by users x data size and CRBs by exhaustive search, out of what their own
  background load leaves free (AR(1) around `bg_mean`, one value per neighbour).
- **Action (27).** BRB split for A's 4 RSUs (12), CRB split (3), and a migration fraction for each
  (direction, service) pair (12, directions N E S W). The candidates of a pair are A's instances of that
  service whose vehicle is already in that neighbour's zone, or is in A and expected to cross into it
  within `mig_window` slots; the most overdue move first.
- **Expected crossing.** From the heading, as if the vehicle drove straight on (default), or from its actual
  route (`route_aware=1`, as if vehicles shared their navigation route). From the heading, an early
  migration can go to the wrong neighbour.
- **Network rule.** An instance on a neighbour whose vehicle is now in a third zone follows it: down for that
  slot, charged `c_mig`. An instance on a neighbour whose vehicle drove back into A stays and pays backhaul.
- **Observation (59).** Vehicles per RSU of A and service (12), per neighbour zone and service (12),
  instances per server and service (15), backlog (3), per direction A's instances expected to leave within
  1 and 2 slots and those already across (12), free CRBs per neighbour (4), time (1).
- **Reward.** As in the corridor: utilities of all vehicles, minus `c_mig` per migration (the agent's and the
  network rule's), minus `c_backlog` per queued task.

### Calibration (measured, 12 episodes under `triage:edge`)

| Setting | Value | Why |
|---|---|---|
| `arrival_rate` | 6.0 trips/slot | 31.1 vehicles under A, the corridor's and the capstone benchmark's load |
| `block_capacity` | 3 | 5.0% of intersection crossings blocked, 0.44 trips per slot not started |
| `bg_mean` | 70 per neighbour | a neighbour hosts about 8.4 instances; 30 free CRBs gives it A's CRBs per instance |
| `max_trip_slots` | 30 | no trip reached it in calibration; it only guards against gridlock |

Capacity counts only our vehicles, which stand for all traffic, hence the small number.

### Choices that differ from the corridor, or from the plan

- 4 RSUs per server instead of 5: about 7.8 vehicles per RSU instead of 6.2, so radio is a little tighter.
- Only trips that start in A are simulated. A neighbour's own traffic is its background load (compute
  only); it does not use the RSUs or block capacity.
- The route is fixed when the trip starts; a blocked vehicle waits rather than taking another shortest route.
- `max_trip_slots` and `warmup_slots` are 30; a reset (30 warm-up slots) takes about 6 ms, a step about 1 ms
  (the corridor: 0.4 ms).
- There is no closed-form corridor special case: the shared slot maths is tested to be identical, and the
  grid's reward is recomputed user by user from the capstone's delay function in a test.

## Hybrid control (`mec/hybrid.py`)

`HybridEnv(env)` lets the agent choose only the migration fractions (3 in the corridor, 12 on the grid); the
`triage` rule chooses the BRB and CRB splits given those migrations. The rule-based policies
`triage:<migration rule>` use exactly the same splits, so a difference between them and a hybrid agent
comes from migration decisions alone. `triage:w<x>` migrates once a vehicle is less than x slots from the
edge (`w0` = `late`, `w1` = `edge`).

```sh
.venv/bin/python train_td3.py --hybrid --gamma 0.98 --env c_mig=0.5 --out runs/hybrid/corridor_cm0.5_g0.98_s0
.venv/bin/python eval_baselines.py --grid --policies triage:w0 triage:w0.5 triage:w1 triage:w1.5 --sweep c_mig 0.2 0.5
```

Results (2 seeds, 1,500 episodes, 20 held-out episodes) are in `runs/hybrid/`; `paired.json` holds the
per-episode returns of each final policy and of the best threshold rule.

## LLM as the policy-improvement step (`llm_search.py`, `mec/llm_policy.py`)

Policy iteration in which Claude does the improvement step. A policy is a short Python function
`policy(s)` returning one migration threshold per group, run through the threshold hybrid (so the splits are
the triage rule's, as for the RL hybrid and the rules). `s` is the observation vector as a readable dict,
so a written policy sees exactly what the RL agent sees.

Each round: evaluate every policy on 12 training episodes (seeds 800000+), show Claude a table of scores
and diagnostics plus the code of the best policies, and ask for new ones. The test episodes (EVAL_SEEDS)
are used once, at the end, on the best training policy, paired against the rule.

- `--objective return`: score = discounted return of the policy's own rollouts (planning).
- `--objective myopic`: score = mean one-slot reward on the rule's states (the gamma = 0 analogue).
- `--dry-run`: random proposals, no API calls. `--budget-usd` stops the search before that spend.

Written code is checked before it runs (no imports, I/O, dunder access, try/except or classes; only
`math` and a short list of builtins), and runs in worker processes.

Needs Anthropic API credentials. Claude Max includes $100 of API credit a month, claimed by linking a
Console organization under claude.ai Settings > Billing > API credits.

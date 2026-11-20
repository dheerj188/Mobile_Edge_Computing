## Results so far (12 training episodes; score = mean one-slot reward on the rule's states; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r4c0 | 4 | Stay at the floor -1, but for service 3 only, raise theta smoothly with the number of vehicles under A, from -1 at 36 vehicles up to +0.5 at 48. This probes whether, in the most crowded slots, freeing a heavy instance (even one just about to leave) pays back its c_mig and lost slot within that slot. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.99 |
| r1c0 | 1 | Never migrate vehicles that are still inside A, and only migrate across-vehicles that crossed more than one slot ago (minimum threshold). This tests whether even the cheapest migrations cost more in the one-slot reward than they free up. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r1c1 | 1 | Halfway between 0 and -1: migrate across-vehicles only once they are at least half a slot past the edge, avoiding the downtime and c_mig cost for the ones that just crossed. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.50 |
| r2c2 | 2 | Raise the threshold continuously with A's backlog of the group's own service, from -1 with no queue up to 0 at 5 or more queued tasks. Remote instances are moved only in proportion to how much their service is congesting A. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r2c3 | 2 | Set theta per group by how many of its instances are already across. When a group has 3 or more remote instances crowding A's compute, migrate them at theta 0; otherwise stay at the floor -1. This tests whether congestion inside a single group matters more than A's total load. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r3c0 | 3 | Stay at the floor -1 for every group, but use theta 0 for a group once it has 2 or more instances across while A is crowded (at least 38 vehicles under A or any backlog). Moving several remote users at once frees enough of A's compute to possibly pay back c_mig within the slot. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r3c2 | 3 | Keep the floor -1, but let the threshold for every group rise toward 0 with how much of A's load is remote instances. Theta grows with the share of all across instances among A's hosted instances, reaching 0 when a quarter of A's instances are remote. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.99 |
| r3c3 | 3 | Use the floor -1 everywhere except heavy services (2 and 3) when A has a queued backlog of that same service. In that case use theta -0.5, so that only the longer-remote users, which almost surely miss the deadline, are migrated. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r4c2 | 4 | Neighbour-aware variant of the floor. Use theta 0 for a group only if it has at least 2 instances across, its target neighbour has plenty of free compute (60 or more blocks), and A is crowded (40 or more vehicles); otherwise -1. Migration is allowed only where both ends favour it. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r4c3 | 4 | Remote-share test. Count all instances hosted on A whose vehicle is already across. When more than 20% of A's instances are remote, use theta 0 for the service-2 and service-3 groups that have any across instances; otherwise -1. The idea is that heavy remote users waste A's compute when they make up a large share of its load. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r5c0 | 5 | Refine the best (r4c0): keep the floor -1, but for services 2 and 3 raise theta toward 0 (never above, so only already-across instances move) as the compute-weighted load on A grows. Load counts instances hosted on A weighted by Gcycles (0.5/0.6/0.8), and the ramp runs from 22 to 30 weighted units. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.99 |
| r5c1 | 5 | Neighbour-capacity veto test: stay at the floor -1. Use theta 0 for a heavy-service group only when it has across instances, its target neighbour has at least 70 free blocks, and A's same-service backlog is positive. Each condition is a necessary piece of a same-slot payback. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r5c2 | 5 | Remote-heavy congestion test: count across instances of services 2 and 3 over all groups. Only when there are 5 or more such instances does freeing them together plausibly pay back c_mig, and then those groups use theta 0; everything else stays at -1. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r6c0 | 6 | Refine the best (r4c0) by tying the service-3 boost to the busiest RSU of A instead of A's total. Service-3 groups go from -1 at 10 vehicles in the fullest RSU up to 0 at 14, so only already-across heavy instances move, and only when one cell is badly overloaded. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.93 |
| r6c1 | 6 | Joint-overload gate: use theta 0 for service-3 groups that have instances across, but only when A has at least 40 vehicles AND some backlog AND 3 or more service-3 instances across in total. Under these conditions freeing 0.8-Gcycle users at once is most likely to rescue other users this slot; otherwise stay at the floor. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r6c2 | 6 | Compute-demand test: estimate A's compute demand as Gcycles over all instances hosted on A. When the remote instances' share of that demand exceeds 30%, use theta 0 for the heavy groups (services 2 and 3) that have across instances; otherwise stay at -1. The trigger is the fraction of compute wasted on users that probably fail, not the raw count of remote users. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r6c3 | 6 | Different probe on the light service: never migrate services 2 and 3. Use theta 0 for service 1 only when A is extremely crowded (44 or more vehicles), because freeing many cheap remote users might relieve the bandwidth and compute split. This tests whether the case r5c3 left out, crowded slots, behaves differently. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r7c0 | 7 | Refine r4c0: keep the floor -1, but give both heavy services (2 and 3) a crowding boost from -1 at 40 vehicles under A up to +0.5 at 50. This tests whether the extreme-load slots that r4c0 helped with also reward migrating service 2. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.99 |
| r7c1 | 7 | Payback estimate per group: migrate a group's across instances (theta 0) only if the compute they free, scaled by how overloaded A is, beats c_mig. Freed value per instance is its Gcycles times the excess of A's vehicle count over 38 divided by 10, and must exceed 0.5; otherwise stay at the floor -1. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r7c2 | 7 | Different idea, a bandwidth-hotspot probe: use theta 0 for any group whose service has 4 or more instances already across (summed over directions) while some RSU of A carries 12 or more vehicles. Many remote users sharing a saturated cell's upload bandwidth may block other users there; otherwise stay at -1. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r7c3 | 7 | Neighbour-headroom probe: stay at -1, but when A has any backlog, use theta 0 for every group (any service) whose target neighbour has at least 80 free blocks and that has instances across. This checks whether a migration pays off in the same slot only when both A is queueing and the destination is nearly idle. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r2c0 | 2 | Keep the floor threshold -1 everywhere, except for service 3 when A is clearly overloaded (backlog queued or at least 36 vehicles under A). Only then does freeing the heavy, probably-failing remote instance pay back c_mig within the same slot. | 49.15 | +4.20 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.95 |
| r4c1 | 4 | Extreme backlog test: keep -1 everywhere, but when A has 3 or more queued tasks of a service, set that service's groups to theta 3. This moves every candidate at once, to see whether the c_backlog saving and the compute freed for others can ever outweigh the migration costs. | 49.14 | +4.20 +/- 0.31 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.99 |
| r3c1 | 3 | Use theta 0 only for service-3 groups when the A RSU nearest that direction is crowded (8 or more vehicles), otherwise -1. This tests whether congestion local to one RSU, rather than A's total load, makes freeing a heavy remote user worthwhile. | 49.14 | +4.19 +/- 0.31 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -1.00 |
| r5c3 | 5 | Opposite probe on the light service: keep services 2 and 3 at the floor -1. Let service 1 migrate at theta 0 only when A is uncrowded (30 or fewer vehicles and no backlog), testing whether cheap migrations are harmless when A has spare capacity. | 49.14 | +4.19 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.83 |
| r2c1 | 2 | Mirror test of r1c2: let light service 1 migrate once across (theta 0) and keep services 2 and 3 at the floor (-1). This checks whether r1c2's small loss came from the heavy services or from service 1. | 49.13 | +4.19 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.67 |
| r1c3 | 1 | Set the threshold by A's load. When A is crowded or has a backlog, freeing A's compute by migrating across-vehicles pays off (theta 0). Otherwise keep the remote instances on A (theta -1). | 49.13 | +4.18 +/- 0.31 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.51 |
| r1c2 | 1 | Set the threshold by service. Heavy service 3 and medium service 2 almost surely miss the delay deadline when served remotely and use a lot of A's compute, so migrate them as soon as they cross (theta 0). Light service 1 may still get utility remotely, so it waits (theta -1). | 49.11 | +4.17 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | -0.33 |
| const_0.0 | 0 | constant threshold 0.0 | 49.09 | +4.15 +/- 0.30 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 0.00 |
| const_0.5 | 0 | constant threshold 0.5 | 47.98 | +3.04 +/- 0.18 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 0.50 |
| rule | 0 | constant threshold 1.0 | 44.94 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| const_1.5 | 0 | constant threshold 1.5 | 41.77 | -3.17 +/- 0.11 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 38.73 | -6.21 +/- 0.10 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 2.00 |

## Code of the best 4
### r4c0 (score 49.15): Stay at the floor -1, but for service 3 only, raise theta smoothly with the number of vehicles under A, from -1 at 36 vehicles up to +0.5 at 48. This probes whether, in the most crowded slots, freeing a heavy instance (even one just about to leave) pays back its c_mig and lost slot within that slot.
```python
def policy(s):
    nA = sum(sum(r) for r in s['vehicles_A_rsu'])
    # Extra threshold for heavy service, growing with crowding of A (0 until 36 vehicles, 1.5 at 48+).
    boost = min(max((nA - 36) / 8.0, 0.0), 1.5)
    out = []
    for g in s['groups']:
        out.append(-1.0 + boost if g['service'] == 3 else -1.0)
    return out
```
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
### r2c2 (score 49.15): Raise the threshold continuously with A's backlog of the group's own service, from -1 with no queue up to 0 at 5 or more queued tasks. Remote instances are moved only in proportion to how much their service is congesting A.
```python
def policy(s):
    out = []
    for g in s['groups']:
        q = s['backlog'][g['service'] - 1]
        # No queue -> floor -1; growing queue -> move toward 0 to free A's compute.
        out.append(-1.0 + min(q, 5.0) / 5.0)
    return out
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
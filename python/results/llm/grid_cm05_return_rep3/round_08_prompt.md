## Results so far (12 training episodes; score = mean discounted return; 'rule' = constant theta 1.0)
| id | round | idea | score | diff vs rule (paired, +/- s.e.) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | mean theta |
|---|---|---|---|---|---|---|---|---|---|---|
| r7c2 | 7 | Test the opposite of r6c1, which lowered theta when A's RSUs were crowded and hurt: gently raise theta by the excess of vehicles under A over the typical 31, because crowded radio cells slow A's users and offloading their compute earlier may help them. | 1274.56 | +20.27 +/- 2.82 | 5.98 | 0.61 | 3.7 | 0.3 | 0.154 | 0.69 |
| r6c2 | 6 | Replace r4c0's linear-capped room with a smoothly saturating one (per-instance blocks p mapped to p/(p+10)) so that differences between tight neighbours matter more and differences between already roomy ones matter less. | 1274.46 | +20.18 +/- 2.91 | 5.97 | 0.60 | 3.6 | 0.3 | 0.154 | 0.69 |
| r7c0 | 7 | Add r5c3's three-slots-left cap (theta at most 0.5) to the current best r6c2, so that late in the episode only vehicles already across or about to cross are migrated, since an early move then has too few slots left to repay its costs. | 1274.30 | +20.02 +/- 2.95 | 5.97 | 0.60 | 3.6 | 0.3 | 0.154 | 0.69 |
| r7c1 | 7 | Make r6c2's A-load response asymmetric: utility falls off sharply once A's compute share pushes delays past the threshold. So theta rises steeply when demand is above typical, and falls only gently when A is light, which avoids needless early moves. | 1274.13 | +19.84 +/- 2.70 | 5.98 | 0.61 | 3.7 | 0.3 | 0.154 | 0.73 |
| r4c0 | 4 | Combine the two best refinements: r3c1's per-instance neighbour room, which counts current and arriving instances, with r3c3's compute-demand measure of A's load (instances weighted by Gcycles). | 1274.12 | +19.84 +/- 3.02 | 5.97 | 0.60 | 3.6 | 0.3 | 0.153 | 0.68 |
| r5c3 | 5 | Extend r4c0's end taper by one slot: with three slots left, cap theta at 0.5 so that only vehicles already across or about to cross are migrated, because a pre-emptive move has too few remaining slots to repay c_mig, the down slot, and possible forced moves. | 1273.97 | +19.69 +/- 3.06 | 5.97 | 0.60 | 3.6 | 0.3 | 0.154 | 0.68 |
| r7c3 | 7 | Merge r6c2's saturating room with r6c0's demand-weighted sharers: count the neighbour's sharers in average-instance equivalents (Gcycles / 0.63), including arrivals and this candidate's own service weight, then saturate with p/(p+10). | 1273.93 | +19.65 +/- 2.88 | 5.97 | 0.60 | 3.6 | 0.3 | 0.154 | 0.69 |
| r6c0 | 6 | Refine r4c0 by measuring the neighbour's room in compute demand rather than in instances: weight its hosted instances by Gcycles, add the expected arrivals at average weight and the candidate's own service weight, so heavy instances need more free blocks before they are moved early. | 1273.79 | +19.51 +/- 3.11 | 5.97 | 0.60 | 3.6 | 0.3 | 0.154 | 0.68 |
| r3c1 | 3 | Use the neighbour's free compute per instance it will host, counting instances already there plus this slot's likely arrivals, instead of raw free compute, so one neighbour is not flooded. | 1273.79 | +19.51 +/- 2.99 | 5.97 | 0.60 | 3.6 | 0.3 | 0.154 | 0.69 |
| r4c2 | 4 | Make A's congestion shift service-aware: scale the load term by each service's compute share, so heavy service 3 is offloaded earlier and light service 1 later, but only when A is busy (unlike the static service split of r1c2, which failed). | 1273.18 | +18.90 +/- 2.94 | 5.97 | 0.60 | 3.6 | 0.3 | 0.154 | 0.69 |
| r5c1 | 5 | Count the neighbour's sharers over a 2-slot horizon (current instances plus those across or leaving within 2 slots), with the room scale raised to 18 to match, so the room signal anticipates the arrivals it is about to receive. | 1272.90 | +18.62 +/- 3.13 | 5.95 | 0.58 | 3.5 | 0.3 | 0.153 | 0.66 |
| r4c3 | 4 | Measure A's congestion after this slot's routine departures: subtract instances already across or leaving within 1 slot (which leave A anyway at theta near 1), so theta rises only when the users who stay on A will be crowded. | 1272.72 | +18.44 +/- 3.44 | 5.94 | 0.57 | 3.5 | 0.3 | 0.151 | 0.63 |
| r5c0 | 5 | Narrow r4c0's neighbour-room tilt and raise its floor (theta 0.75 + 0.5*room, clipped to [0.6, 1.4]); widening the tilt in r4c1 hurt, so this tests whether a gentler tilt does better. | 1272.61 | +18.33 +/- 2.91 | 5.98 | 0.61 | 3.7 | 0.3 | 0.155 | 0.71 |
| r3c3 | 3 | Measure A's load as compute demand (instances weighted by Gcycles per service) rather than a raw count, combined with r2c0's stronger free-capacity tilt and the end taper. | 1272.48 | +18.20 +/- 2.74 | 5.98 | 0.61 | 3.7 | 0.3 | 0.155 | 0.69 |
| r3c0 | 3 | Refine the best policy (r2c3): keep its continuous A-load shift, use a free-capacity tilt between r2c3's and r2c0's (0.6 wide), and add r2c1's penultimate-slot taper that migrates only vehicles already across. | 1271.83 | +17.55 +/- 2.60 | 6.00 | 0.62 | 3.7 | 0.3 | 0.156 | 0.73 |
| r6c3 | 6 | New signal on top of r4c0: the share of a neighbour's hosted instances whose vehicle is no longer in that zone (it turned back into A or moved on) estimates how often moves towards that side are wasted, so lower theta for directions with many such strays. | 1271.78 | +17.50 +/- 3.27 | 5.96 | 0.59 | 3.6 | 0.3 | 0.154 | 0.66 |
| r5c2 | 5 | Different formulation: set theta from the relative advantage of the neighbour, its free compute per sharer against A's 100 blocks per user staying on A, so A's load and the neighbour's room enter through one comparable ratio rather than two separate additive terms. | 1271.14 | +16.85 +/- 2.42 | 6.04 | 0.66 | 3.8 | 0.3 | 0.156 | 0.83 |
| r3c2 | 3 | Test a stronger A-load response than r2c3 (steeper slopes on instance count and backlog, wider clip range) to check whether offloading should react more sharply to A's congestion. | 1269.68 | +15.39 +/- 2.62 | 6.02 | 0.65 | 3.8 | 0.3 | 0.158 | 0.72 |
| r2c3 | 2 | Continuous A-load control: theta grows with the number of instances on A relative to its typical ~31 and with backlog, with a milder free-capacity tilt per direction, so offloading responds proportionally rather than in steps. | 1269.35 | +15.06 +/- 2.40 | 6.11 | 0.65 | 3.7 | 0.2 | 0.158 | 0.78 |
| r6c1 | 6 | Add a radio-crowding correction to r4c0: when many vehicles are under A's RSUs, uploads are slow and a pre-emptively migrated vehicle still in A pays a hop that pushes it past 0.5 s, so lower theta by the vehicle excess over the typical 31. | 1266.95 | +12.66 +/- 3.43 | 5.95 | 0.58 | 3.5 | 0.3 | 0.155 | 0.66 |
| r2c0 | 2 | Combine the two best signals additively: scale theta by the neighbour's free compute (as in r1c3) and shift it by A's congestion (as in r1c1), with no migrations in the final slot. | 1266.79 | +12.51 +/- 3.26 | 6.06 | 0.62 | 3.6 | 0.3 | 0.157 | 0.76 |
| r2c1 | 2 | Refine r1c3 with an end-of-episode taper: in the penultimate slot migrate only vehicles already across (one remaining slot barely repays c_mig plus a down slot), and none in the final slot. | 1265.46 | +11.17 +/- 3.23 | 6.00 | 0.63 | 3.7 | 0.3 | 0.157 | 0.78 |
| r1c3 | 1 | Direction-specific theta scaled by the neighbour's free compute: migrate early towards neighbours with spare capacity, and late towards busy ones where a migrated instance may be poorly served. | 1261.83 | +7.54 +/- 3.80 | 6.07 | 0.62 | 3.6 | 0.5 | 0.160 | 0.79 |
| r4c1 | 4 | Widen r3c1's room tilt and lower its floor, so that towards a neighbour with almost no compute per instance only vehicles already across are migrated (theta near 0.2) and roomy neighbours still get early moves. | 1261.41 | +7.13 +/- 4.56 | 5.90 | 0.54 | 3.3 | 0.4 | 0.153 | 0.51 |
| r1c1 | 1 | Raise theta when A is congested (backlog or many hosted instances) to offload A's compute earlier, and lower it slightly when A is lightly loaded to avoid premature migrations of vehicles that may turn back. | 1260.79 | +6.50 +/- 1.17 | 6.19 | 0.72 | 3.9 | 0.2 | 0.163 | 0.89 |
| r2c2 | 2 | Reverse of the failed service split: light service 1 tolerates the 1-hop penalty and uses little of A's compute, so migrate it later (fewer forced migrations after turns), keeping the free-capacity scaling for services 2 and 3 and dropping the service-1 discount when A is queueing. | 1259.06 | +4.78 +/- 4.19 | 6.02 | 0.59 | 3.5 | 0.5 | 0.158 | 0.70 |
| r1c0 | 1 | Constant theta 1.0, except in the final slot where theta is -1, because a migration then costs c_mig and a lost slot with no future slot left to benefit. | 1255.42 | +1.14 +/- 0.63 | 6.22 | 0.74 | 4.0 | 0.2 | 0.165 | 0.95 |
| rule | 0 | constant threshold 1.0 | 1254.28 | +0.00 +/- 0.00 | 6.38 | 0.74 | 4.0 | 0.1 | 0.165 | 1.00 |
| r1c2 | 1 | Service-specific thresholds: light service 1 tolerates the 1-hop penalty and needs little A compute, so migrate it later; heavy service 3 fails remotely and loads A, so migrate it earlier. | 1244.61 | -9.67 +/- 2.19 | 6.27 | 0.79 | 4.5 | 0.2 | 0.170 | 0.95 |
| const_0.5 | 0 | constant threshold 0.5 | 1235.27 | -19.02 +/- 7.96 | 6.02 | 0.51 | 3.1 | 2.0 | 0.164 | 0.50 |
| const_0.0 | 0 | constant threshold 0.0 | 1180.39 | -73.90 +/- 14.03 | 5.97 | 0.51 | 3.1 | 5.4 | 0.186 | 0.00 |
| const_1.5 | 0 | constant threshold 1.5 | 1165.47 | -88.81 +/- 4.86 | 6.98 | 1.24 | 8.0 | 0.0 | 0.211 | 1.50 |
| const_2.0 | 0 | constant threshold 2.0 | 1093.19 | -161.10 +/- 7.41 | 7.29 | 1.47 | 10.7 | 0.0 | 0.246 | 2.00 |

## Code of the best 4
### r7c2 (score 1274.56): Test the opposite of r6c1, which lowered theta when A's RSUs were crowded and hurt: gently raise theta by the excess of vehicles under A over the typical 31, because crowded radio cells slow A's users and offloading their compute earlier may help them.
```python
def policy(s):
    inst = s["instances_on"]["A"]
    demand = 0.5 * inst[0] + 0.6 * inst[1] + 0.8 * inst[2]
    backlog = sum(s["backlog"])
    load = 0.05 * (demand - 19.6) + 0.1 * min(backlog, 3.0)
    # Radio crowding under A's RSUs, relative to the typical 31 vehicles.
    veh = 0
    for r in s["vehicles_A_rsu"]:
        veh += sum(r)
    radio = min(0.15, max(-0.15, 0.01 * (veh - 31.0)))
    out = []
    for g in s["groups"]:
        d = g["direction"]
        lv = s["leaving"][d]
        sharers = sum(s["instances_on"][d]) + lv["across"] + lv["within_1"] + 1.0
        p = max(0.0, s["free_crb"][d]) / sharers
        room = p / (p + 10.0)
        theta = 0.65 + 0.8 * room + load + radio
        theta = min(1.5, max(0.5, theta))
        if s["t"] > 0.94:
            theta = min(theta, 0.0)
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```
### r6c2 (score 1274.46): Replace r4c0's linear-capped room with a smoothly saturating one (per-instance blocks p mapped to p/(p+10)) so that differences between tight neighbours matter more and differences between already roomy ones matter less.
```python
def policy(s):
    inst = s["instances_on"]["A"]
    # Compute demand on A in Gcycles; typical is about 19.6.
    demand = 0.5 * inst[0] + 0.6 * inst[1] + 0.8 * inst[2]
    backlog = sum(s["backlog"])
    load = 0.05 * (demand - 19.6) + 0.1 * min(backlog, 3.0)
    out = []
    for g in s["groups"]:
        d = g["direction"]
        lv = s["leaving"][d]
        sharers = sum(s["instances_on"][d]) + lv["across"] + lv["within_1"] + 1.0
        p = max(0.0, s["free_crb"][d]) / sharers
        # Saturating room: 0 when full, 0.6 at 15 blocks per instance, approaching 1 when very roomy.
        room = p / (p + 10.0)
        theta = 0.65 + 0.8 * room + load
        theta = min(1.5, max(0.5, theta))
        if s["t"] > 0.94:
            theta = min(theta, 0.0)
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```
### r7c0 (score 1274.30): Add r5c3's three-slots-left cap (theta at most 0.5) to the current best r6c2, so that late in the episode only vehicles already across or about to cross are migrated, since an early move then has too few slots left to repay its costs.
```python
def policy(s):
    inst = s["instances_on"]["A"]
    # Compute demand on A in Gcycles; typical is about 19.6.
    demand = 0.5 * inst[0] + 0.6 * inst[1] + 0.8 * inst[2]
    backlog = sum(s["backlog"])
    load = 0.05 * (demand - 19.6) + 0.1 * min(backlog, 3.0)
    out = []
    for g in s["groups"]:
        d = g["direction"]
        lv = s["leaving"][d]
        sharers = sum(s["instances_on"][d]) + lv["across"] + lv["within_1"] + 1.0
        p = max(0.0, s["free_crb"][d]) / sharers
        # Saturating room in [0, 1).
        room = p / (p + 10.0)
        theta = 0.65 + 0.8 * room + load
        theta = min(1.5, max(0.5, theta))
        # Three slots left: no pre-emptive moves.
        if s["t"] > 0.91:
            theta = min(theta, 0.5)
        if s["t"] > 0.94:
            theta = min(theta, 0.0)
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```
### r7c1 (score 1274.13): Make r6c2's A-load response asymmetric: utility falls off sharply once A's compute share pushes delays past the threshold. So theta rises steeply when demand is above typical, and falls only gently when A is light, which avoids needless early moves.
```python
def policy(s):
    inst = s["instances_on"]["A"]
    demand = 0.5 * inst[0] + 0.6 * inst[1] + 0.8 * inst[2]
    over = demand - 19.6
    backlog = sum(s["backlog"])
    # Steep above typical demand, gentle below it.
    load = 0.07 * max(over, 0.0) + 0.03 * min(over, 0.0) + 0.1 * min(backlog, 3.0)
    out = []
    for g in s["groups"]:
        d = g["direction"]
        lv = s["leaving"][d]
        sharers = sum(s["instances_on"][d]) + lv["across"] + lv["within_1"] + 1.0
        p = max(0.0, s["free_crb"][d]) / sharers
        room = p / (p + 10.0)
        theta = 0.65 + 0.8 * room + load
        theta = min(1.5, max(0.5, theta))
        if s["t"] > 0.94:
            theta = min(theta, 0.0)
        if s["t"] > 0.96:
            theta = -1.0
        out.append(theta)
    return out
```

Propose 4 new policies. Make them different from each other and from what has been tried: refine the current best, and also test at least one different idea. Differences smaller than about two standard errors are likely noise.
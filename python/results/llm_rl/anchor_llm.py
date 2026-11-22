def policy(s):
    n_a = sum(s["instances_on"]["A"])
    across = 0
    w1 = 0
    w12 = 0
    for g in s["groups"]:
        across += g["across"]
        w1 += g["within_1"]
        w12 += g["within_1_to_2"]
    proj = n_a - across + 6.0
    queued = sum(s["backlog"])
    target = 30.0 - min(6.0, 2.0 * queued)
    excess = proj - target
    if excess <= -4:
        base = 0.3
    elif excess <= 0:
        base = 0.4
    elif excess < w1:
        base = 0.4 + 0.6 * excess / max(1.0, w1)
    else:
        base = 1.0 + 0.3 * min(1.0, (excess - w1) / max(1.0, w12))
    spare = excess <= -4 and queued == 0
    out = []
    for g in s["groups"]:
        if s["t"] > 0.96:
            out.append(-1.0)
            continue
        free = s["free_crb"][g["direction"]]
        theta = base
        if free < 20:
            theta -= 0.3
        elif free > 50:
            theta += 0.1
        theta = max(0.0, theta)
        if spare and g["service"] == 1:
            theta = -0.3
        # Nearly full neighbour and A not over target: lighter users stay on A.
        if free < 12 and excess <= 0 and g["service"] < 3:
            theta = -0.3
        out.append(theta)
    return out

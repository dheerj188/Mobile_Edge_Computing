def potential(s):
    remote = 0.0
    mismatch = 0.0
    for d in ('N', 'E', 'S', 'W'):
        remote += s['leaving'][d]['across']
        inst = sum(s['instances_on'][d])
        veh = sum(s['vehicles_zone'][d])
        mismatch += max(0, inst - veh)
    return -0.8 * remote - 0.4 * mismatch
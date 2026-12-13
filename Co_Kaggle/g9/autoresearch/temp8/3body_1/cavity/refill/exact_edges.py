"""Conservative finite-pool conflict upper bound using exact coordinates and outward trig bounds."""
from fractions import Fraction as F
import math
import numpy as np
from certificate import trig, S, Q

def proved(pool, i, j):
    # Match the exact decimal pose text emitted to v20. Fixed-point coordinates
    # err by <1 grid unit; trig from rational Taylor by <2/Q per coefficient.
    raw = [[F(format(x, '.16g')) for x in row] for row in pool]
    xy = np.array([[math.floor(x * S), math.floor(y * S)] for x, y, _ in raw], dtype=np.int64)
    assert np.abs(xy).max() < 64 * S
    ang = [a for x, y, a in raw]
    uniq = {a: k for k, a in enumerate(sorted(set(ang)))}
    ids = np.array([uniq[a] for a in ang], int)
    sort = sorted(uniq)
    cs = np.array([trig(a) for a in sort], dtype=np.int64)
    t = np.empty((len(sort), len(sort)), dtype=np.int64)
    for k, a in enumerate(sort):
        for l, b in enumerate(sort):
            c, s = trig(a - b)
            t[k, l] = Q + max(0, abs(c) - 2) + max(0, abs(s) - 2)
    d = xy[i] - xy[j]
    dx, dy = d.T
    adj = 2 * (abs(dx) + abs(dy)) + Q - 1

    def upper(k):
        co, si = cs[ids[k]].T
        return (np.maximum(abs(dx * co + dy * si), abs(-dx * si + dy * co)) + adj) // Q + 2
    # On a normal of either square, the threshold is (1+|cos Δ|+|sin Δ|)/2.
    # Strictly below all four thresholds certifies *interior* overlap. Leaving
    # uncertain pairs compatible gives an upper, never an inflated lower bound.
    return 2 * Q * np.maximum(upper(i), upper(j)) < S * t[ids[i], ids[j]]

"""Count-only preflight. Python standard library; no pose inputs, solver or search for positions."""
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from math import isqrt
import json
import sys

PIN = "241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
EXCLUDE = {403, 444, 730, 785, 962}
D = 10**15
GUARD = D // 10**9
T = 1 << 18
END = (T * 414214 + 999999) // 10**6
LEVELS = 11
JITTER = 15 * D // 1000  # full transverse band, not half-width


def read(path):
    raw = Path(path).read_bytes()
    assert sha256(raw).hexdigest() == PIN
    table = {}
    for line in raw.decode().splitlines()[1:]:
        n, side = line.split(",")
        if int(n) in EXCLUDE:
            continue
        x = D * Decimal(side)
        assert int(x) == x
        table[int(n)] = int(x)
    return table


def cases(table):
    # Larger chambers are a relaxation. For each (k,h,z) keep its largest
    # allowed side across target n and ordinary lifts, not separate trials.
    tasks = {}
    ordinary = 0
    for n, value in table.items():
        j = isqrt(n)
        r = n - j*j
        if not r:
            continue
        a = min(D, value - j*D + GUARD)
        assert 0 < a <= D
        for m in range(j-1):
            # If no strip gains a tile, a root would be just the central
            # extra count with ordinary frames. Check every possible root.
            for old in range(m*m+r, (m+1)**2):
                if old in table:
                    margin = (value-j*D) - (table[old]-m*D)
                    ordinary = max(ordinary, margin)
        for size in range(2, j+1):
            for h in range(2, size//2+1):
                k, m = size-h, size-2*h
                C = max([m*m] + [u for u in range(m*m+1, (m+1)**2)
                                 if u in table and table[u] < (m+1)*D
                                 and table[u] <= m*D + a])
                # The optimistic enlarged center may itself meet r. The
                # actual smaller one still needs at least one extra.
                z = max(1, (r - (C-m*m) + 3)//4)
                if z >= h or z*D > h*a:
                    continue
                key = (k, h, z)
                tasks[key] = max(tasks.get(key, 0), a)
    assert ordinary <= GUARD
    return tasks, ordinary


@lru_cache(None)
def axis(i):
    # Outward rounding: these are floors; the floor plus one is an upper.
    return (T*T-i*i)*D//(T*T+i*i), 2*i*T*D//(T*T+i*i)


def min_markers(lengths, scale):
    # Test each open phase cell (0, 1/2), using 2*phase as the event
    # variable. Intervals have lengths in integer multiples of 1/scale.
    # Coincident events are processed together, never as separate changes.
    events = Counter()
    total = 0
    for length in lengths:
        n, rem = divmod(length, scale)
        if n % 2:
            total += n
            events[scale-rem] += 1
        else:
            total += n+1
            events[rem] -= 1
    best = total
    for event, add in sorted(events.items()):
        if event < scale:
            total += add
            best = min(total, best)
    return best


def marker_room(w, h, lo, hi, full):
    # All constants w,h and trigonometric bounds scaled by D.
    # Lengths and products scaled by D^2. Swap w and h for the other axis.
    ch, sl = axis(lo)
    cl, sh = axis(hi)
    cs = min(ch*sl, cl*sh)
    ch += 1
    sh += 1
    q = h // cl
    if sl:
        q = min(q, w // sl)
    lengths = []
    for i in range(1, q+1):
        a = ch*w + sh*h - 2*i*cs
        p = cl*cl*(sl + i*cl - h) // sh
        b = sl*sl*(cl + i*sl - w) // ch
        if full:
            # Multiply after floor; this rounds the deduction downward.
            a -= 2*max(0, p, b)
        else:
            # Conservative first pass: at most twice the larger deduction.
            a -= max(0, p) + max(0, b)
        if a <= 0:
            break
        lengths.append(a)
    return min_markers(lengths, D*D)


def tracks(w, h, lo, hi):
    ch, sl = axis(lo)
    cl, sh = axis(hi)
    cs = min(ch*sl, cl*sh)
    pitch = D - JITTER
    q = (h*D - sl*pitch)//(cl*D)
    if sl:
        q = min(q, (w*D - cl*pitch)//(sl*D))
    return sum(max(0, ((ch+1)*w+(sh+1)*h - 2*i*cs)//(D*pitch))
               for i in range(1, q+1))


def unresolved(key, a, mode):
    k, h, z = key
    goal = k*h + z
    w, b = k*D+a, h*D
    queue = [(0, END, LEVELS)]
    pending = []
    visited = 0
    while queue:
        lo, hi, depth = queue.pop()
        visited += 1
        cl, sh = axis(hi)
        if (h+1)*cl - (h-1)*(sh+1) >= h*D:
            continue
        if mode == "bands" and max(tracks(w, b, lo, hi), tracks(b, w, lo, hi)) < goal:
            continue
        sharp = mode != "first"
        if marker_room(w, b, lo, hi, sharp) < goal:
            continue
        if marker_room(b, w, lo, hi, sharp) < goal:
            continue
        if not depth:
            if pending and pending[-1][1] == lo:
                pending[-1][1] = hi
            else:
                pending.append([lo, hi])
            continue
        mid = (lo+hi)//2
        queue.extend(((mid, hi, depth-1), (lo, mid, depth-1)))
    return pending, visited


def distribution(keys):
    return dict(sorted(Counter(z for k, h, z in keys).items()))


def digest(obj):
    return sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def main():
    table = read(sys.argv[1])
    tasks, ordinary = cases(table)
    result = {"table": PIN, "excluded": sorted(EXCLUDE), "cases": len(tasks),
              "by_extra": distribution(tasks), "ordinary_max_gain_scaled": ordinary,
              "scale": D, "t_denominator": T, "t_end_numerator": END,
              "depth": LEVELS, "width_guard_scaled": GUARD,
              "track_band_scaled": JITTER,
              "case_table_sha256": digest(sorted(tasks.items()))}
    assert (T+END)**2 > 2*T*T
    assert min_markers([4, 6, 8], 1) == 18
    assert min_markers([3, 5, 7], 1) == 15
    assert min_markers([3, 5], 2) == 4  # individual floors would give 3
    assert marker_room(7*D, 6*D, 0, 1, True) == 42
    assert tracks(7*D, 6*D, 0, 1) == 42
    # Non-track calibration outside the windmill strip aspect: at 45 degrees
    # an alternating two-wall zigzag fits 13 in 1.99 by 12, by chord length.
    for w, h in ((199*D//100, 12*D), (12*D, 199*D//100)):
        assert marker_room(w, h, END-2, END, True) >= 13
        assert tracks(w, h, END-2, END) < 13
    previous = set(tasks)
    for mode in ("first", "sharp", "bands"):
        unknown = {}
        total = 0
        for key in sorted(tasks):
            runs, v = unresolved(key, tasks[key], mode)
            total += v
            if runs:
                unknown[key] = runs
        assert set(unknown) <= previous
        previous = set(unknown)
        result[mode] = {"unresolved": len(unknown), "by_extra": distribution(unknown),
                        "interval_nodes": total, "closed": len(tasks)-len(unknown),
                        "minimum_height_open": min((h for k,h,z in unknown), default=None),
                        "merged_intervals_sha256": digest(sorted(unknown.items()))}
        if len(sys.argv) > 2 and mode == sys.argv[2]:
            print(json.dumps(sorted(unknown.items())))
            return
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

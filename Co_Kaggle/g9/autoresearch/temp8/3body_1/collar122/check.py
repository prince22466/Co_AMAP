"""Static count proof for an ideal solid diamond. No layouts or external data."""
from fractions import Fraction as F
from math import ceil, floor
from itertools import product
import json

W = F("11.527")
P = (F(".528"), F(".999"))
E = F(".000001")  # independent open perturbations on x and y phases
R0, R1 = F("3.5355339059"), F("3.5355339060")
SHORT = F(".770")
LOW, HIGH = F(".527"), F(".993")
EXTERIOR = 122 - 25


def global_bounds():
    assert 2*R0**2 < 25 < 2*R1**2
    sqrt2_lo = 2*R0/5
    width = W-11
    # Possible p+q interval is wider than every open gap between
    # registrations admitting eight consecutive projected integers.
    assert 7 < 2*R0 < 2*R1 < 8 and 2*(1-width) > 8-2*R0
    assert P[0]-E > width and P[1]+E < 1
    gap = max(P[1]-P[0], 1-P[1]+P[0]) + 2*E
    assert P[0]+E < 1 and P[1]-E > P[0]+E
    # Neither a preceding nor a following coset member can be nearest
    # to a center at least 1/2 inside both walls.
    assert all(p+E-1 < 0 and p-E+11 > W for p in P)
    q = F(".2071")
    assert sqrt2_lo - 2*q > 1
    assert (gap-q)**2 + (gap/2)**2 < F(1,4)
    assert gap-q < F(".5") and sqrt2_lo - 2*(gap-q) > SHORT
    assert 8*7//2 == 28 and EXTERIOR - (121-28) == 4
    return {"translation_minimum": 4, "max_phase_gap": str(gap),
            "chord_lower": str(SHORT), "coset_minimum_per_unit": 2}


def marker_count(c):
    # U,V integer indices i+j, i-j have the same parity. Enclose
    # each whole range over phase perturbations, no endpoint ambiguity.
    result = {}
    for p, q in product(P, repeat=2):
        ranges = []
        for b in (2*c-p-q, q-p):
            left = (ceil(b-2*E-R1), ceil(b+2*E-R0))
            right = (floor(b-2*E+R0), floor(b+2*E+R1))
            assert left[0] == left[1] and right[0] == right[1]
            ranges.append([left[0], right[0]])
        n = sum((x-y)%2 == 0 for x in range(ranges[0][0], ranges[0][1]+1)
                for y in range(ranges[1][0], ranges[1][1]+1))
        assert n == 28
        result[f"{p},{q}"] = ranges
    assert 4*EXTERIOR - 4*(121-28) == 16
    return result


def inventory(c):
    ordered = []
    receipt = []
    sums = [0, 0]
    high_nodes = set()
    for x, family in sorted((p+j, f) for f,p in enumerate(P) for j in range(11)):
        low = R0-abs(x-c)-E
        high = R1-abs(x-c)+E
        assert high < 0 or low > 0
        if high < 0:
            components = {"whole": (W,W)}
        else:
            components = {"below": (c-high, c-low), "above": (W-c-high,W-c-low)}
        data = []
        for name, (l,u) in components.items():
            n = floor(l)
            assert l > 0 and n == floor(u)
            sums[family] += n
            ceiling = u-n
            if ceiling > LOW:
                assert l-n > LOW and ceiling <= HIGH
                high_nodes.add((x,name))
            data.append([n, ceil(ceiling*10**6)])
        ordered.append([(x,name) for name in components])
        # Each component: [integer capacity, residual upper in millionths].
        receipt.append([int(x*1000), *data])

    adjacency = {a:set() for row in ordered for a in row}
    for left,right in zip(ordered, ordered[1:]):
        for a,b in product(left,right):
            if a[1] == b[1] or "whole" in (a[1],b[1]):
                adjacency[a].add(b)
                adjacency[b].add(a)
    return receipt,sums,adjacency,high_nodes


def graph_bound(adjacency, high):
    # In the short-chord multigraph, d counts physical tiles, not merely
    # distinct neighboring nodes. No vertex can have d > EXTERIOR.
    high_pairs = sorted((a,b) for a in high for b in adjacency[a] if b in high and a<b)
    exceptions = {}
    for a, near in adjacency.items():
        if a in high:
            assert all(2*ceil(SHORT*d-HIGH) >= d for d in range(2,EXTERIOR+1))
            continue
        H = near & high
        assert len(H) <= 2
        for d in range(EXTERIOR+1):
            credit = ceil(SHORT*d-LOW)
            for r in range(min(d,len(H))+1):
                if 2*credit >= d+r:
                    continue
                assert (d,r,2*credit)==(3,2,4)
                # Both distinct high neighbors would be singletons. A
                # third edge cannot be parallel to either of those edges.
                if not near-high:
                    continue
                assert len(near-high)==1
                b = next(iter(near-high))
                assert not adjacency[b]&high
                assert all(2*ceil(SHORT*j-LOW)>=j+1 for j in range(1,EXTERIOR+1))
                exceptions[a] = b
    assert len(set(exceptions.values())) == len(exceptions)
    assert not (set(exceptions) & set(exceptions.values()))
    tag = lambda a: str(int(1000*a[0])) + ":" + a[1]
    return {"high_high_pairs": [[tag(a),tag(b)] for a,b in high_pairs],
            "possible_half_credit_transfers": {tag(a):tag(b) for b,a in exceptions.items()},
            "all_possible_distinct_adjacencies": sum(map(len,adjacency.values()))//2}


def run(shift):
    c = (W-shift)/2
    assert c-R1 > 0 and c+R1 < W
    ranges = marker_count(c)
    lines, sums, adj, hi = inventory(c)
    cert = graph_bound(adj,hi)
    debit = len(cert["high_high_pairs"])
    assert (sums,debit)==(([90,90],0) if shift==0 else ([89,89],2))
    E_min = 2*EXTERIOR - sum(sums) - debit
    assert E_min == 14
    return {"center_xy":str(c), "four_phase_UV_ranges":ranges,
            "four_phase_minimum":8, "lines_x_milli_cap_residual_micro":lines,
            "integer_slots":sums, "graph":cert, "min_non_upright_exterior":E_min}


if __name__ == "__main__":
    print(json.dumps({"global":global_bounds(), "centered":run(0),
                      "half_offset":run(1)}, indent=2, sort_keys=True))

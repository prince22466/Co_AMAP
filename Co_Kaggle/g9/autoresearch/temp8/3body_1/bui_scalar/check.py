"""Upper arithmetic for the complete-support switch family; no geometry."""
from csv import DictReader
from fractions import Fraction as F
from hashlib import sha256
from math import isqrt
from pathlib import Path
import json
import sys

INPUTS = [
    ("gaps.csv", "submission_9_side",
     "728ec909e4bae01e0cf3c87982761213231df6bfcfcc825db0701316ea3a4ff5"),
    ("s13_scalar_spans_only.csv", "L",
     "241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"),
]
EXCLUDE = {12, 18, 28, 38, 39, 124, 202, 232}
M = 10**18
NANO = 10**9


def need(test):
    if not test:
        raise ArithmeticError("invalid input or inequality")


def widths(root, src):
    name, field, pin = INPUTS[src]
    path = root / name
    need(sha256(path.read_bytes()).hexdigest() == pin)
    result = {}
    with path.open() as f:
        for record in DictReader(f):
            n = int(record["n"])
            k = isqrt(n)
            if k < 2 or k*k == n or n in EXCLUDE:
                continue
            L = F(record[field]) + F(src, 10**12)
            goal = L - F(isqrt(n*M*M), 500*M)
            W = -((-goal*NANO)//1) * (M//NANO)
            need(k*M < W < (k+1)*M)
            result[n] = W
    need(len(result) == 959)
    return result


def event_cap(k, q, W, H, e, r):
    # All nine residual checks have D=1. e/M <= sqrt(q^2+1)-q < (e+1)/M.
    best = k*k
    for h in range(1, H+1):
        C = (q+1)*W - 2*M - h*(q*M+e)  # upper q(A+B)
        for a in range(h+1):
            # qA = m - a*e_true: all left jumps, including the left wall.
            low = k-1 + (a*e+M-1)//M
            high = (C-(k-1)*M+a*(e+1))//M
            for m in range(low, high+1):
                A = m*M-a*e
                B = C-m*M+a*(e+1)

                def bank(X):
                    def term(i, p):
                        return (X-i*M+p*(e+1))//(q*M)

                    first = sum(term(i, h) for i in range(r))
                    tail = [sum(term(i, p) for i in range(r, k))
                            for p in range(h+1)]
                    return (first + max(x-j for j,x in enumerate(tail)),
                            first + tail[h])

                a1, a2 = bank(A)
                b1, b2 = bank(B)
                upper = h*(k+1) + max(a1+b1, a2+b2-h)
                best = max(best, min(upper, k*k+h))
    return best


def scan(sides):
    records, finite, details = [], 0, {}
    for n, W in sorted(sides.items()):
        k = isqrt(n)
        for q in range(2, (k+2)//2):  # precisely 2q < k+1
            finite += 1
            root = isqrt((q*q+1)*M*M)
            e = root-q*M
            delta = W-k*M
            bonus = [((delta+j*M)*(root+1)-M*M)//(q*M*M)-j
                     for j in range(1, k+1)]
            D = bonus[-1]
            if D <= 0:
                continue
            H = ((q+1)*W-2*k*M)//root
            # q*M-scaled residual bound: the two cap losses contribute
            # k//q * q(q-1) + rem(rem-1), less the phase drift allowance.
            blocks, rem = divmod(k, q)
            lost = (blocks*q*(q-1)+rem*(rem-1))*M
            rate = max(q*M*d-j*e for j,d in enumerate(bonus, 1))
            rate += 2*(q-1)*(e+1)
            excess = k*((q+1)*delta-M) - lost + H*max(rate, 0)
            cap = k*k + min(H*D, excess//(q*M))
            if n == 200 and q == 2:
                details = {"width_nanounits": W//(M//NANO), "H": H,
                           "D": D, "residual_cap": cap}
            if cap >= n:
                need(D == 1)
                r = k - (bonus.index(1)+1)
                upper = event_cap(k, q, W, H, e, r)
                records.append([n, q, cap, upper])
                need(upper < n)
    return {"finite_pairs": finite, "n200_q2": details,
            "remaining_n_q_cap_event": records, "unresolved": 0}


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path("../../..")
    s9, s13 = (widths(root,i) for i in (0,1))
    need(s9.keys() == s13.keys())
    print(json.dumps({
        "width_count": len(s9), "different_by_over_one_nanounit":
            sum(abs(s9[n]-s13[n]) > M//NANO for n in s9),
        "n367_nanounits": [W[367]//(M//NANO) for W in (s9,s13)],
        "excluded": sorted(EXCLUDE),
        "s9": scan(s9), "s13": scan(s13),
    }, indent=2))

"""Original FeMoCo only: finite rank/resource stress envelope.

This is not a quantum circuit or an acceptance calculation. Lookup T prices,
lambda and batch size are explicit scenarios. Geometry and chemistry relaxations
are necessary properties only.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import sys
import numpy as np

N = 76
TARGET = 3355599588.3155375 / 30
LAM_FLOOR = math.sqrt(559.1324731485038 * 3.914898)
BANDS = (1000, 1300, 1500, 1750, 2000, 2250)
BITS = (4, 5, 6, 7, 8)
BATCHES = (5, 9, 13)
WATCH = (
    (16,20,20),(27,15,12),(30,14,13),(35,15,12),(32,16,14),(18,24,18),
    (20,25,18),(18,30,24),(24,25,18),(16,25,23),(15,30,22),(12,32,28),
)


def div_up(a, b):
    return (a + b - 1) // b


def ceil_log2(n):
    return (n - 1).bit_length()


@lru_cache(maxsize=16384)
def qrom(n, width):
    k = max(0., .5 * math.log2(n / width))
    lo, hi = math.floor(k), math.ceil(k)
    a, b = 1 << lo, 1 << hi
    pow2 = a if n/a + width*(a-1) <= n/b + width*(b-1) else b
    return pow2, div_up(n, pow2) + width*(pow2 - 1)


@lru_cache(maxsize=65536)
def prep(R, B, C, bits):
    rc = R * C
    xo = N + rc
    xl = ceil_log2(xo)
    b1, b2 = xl + 10, ceil_log2(B) + 11
    outer_k, outer_qrom = qrom(xo, b1)
    outer_to = 8*xl + outer_qrom + qrom(xo, 1)[1] + 2*b1 + 1
    outer_pe = 2*xl + 22
    outer_te = xl - ceil_log2(outer_k) + outer_k*b1 + max(0, xl-2)
    inner_k, _ = qrom(rc * B, b2)
    while ceil_log2(rc*div_up(B,inner_k))+(inner_k-1)*b2 >= bits*(N-1):
        if inner_k == 1:
            raise ValueError("unavailable official optimization")
        inner_k //= 2
    bl = ceil_log2(B+1)
    inner_pe = bl + b2 + 10 + ceil_log2(R) + 4
    inner_te = ceil_log2(rc*div_up(B+1,inner_k))+(inner_k-1)*b2+max(0,bl-2)
    while inner_k > B:
        inner_k //= 2
    inner_to = (rc*div_up(B+1,inner_k) + inner_k*b2 + qrom(rc,B+1)[1]
                + B+1 + N + b2 + 8*bl)
    return (outer_to + inner_to + 2*(N-1)*(2*bits-1), outer_pe+inner_pe, max(outer_te,inner_te), inner_te)


def official(R, B, C, bits):
    m = SpinFreeData_V1(R,B,C,N,10,bits)
    o, i = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
    return (m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations(),
            o["persistent"]+i["persistent"], max(o["temporary"], i["temporary"]), i["temporary"])


def chemistry(tails, r, b, c):
    m = r*min(b,c)
    a, s = r*b*(b-1)//2, r*b*(b+1)//2
    ctm, ant, sym = tails
    free = float(ctm[min(m,len(ctm)-1)])
    combined = math.hypot(ant[min(a,len(ant)-1)],sym[min(s,len(sym)-1)])
    return m, free, combined


def budget(t, pers, temp, rows, bits, j, lam, width):
    angle_temp = width - ceil_log2(rows) - j*bits
    if angle_temp < 0:
        return None
    q = pers + j*bits + max(temp, angle_temp)
    return q, math.floor(.5*(TARGET/(lam*q) - t))


def card(R, B, C, bits, j, lam, width, ch):
    t,p,s,it = prep(R,B,C,bits)
    assert (t,p,s,it) == official(R,B,C,bits), (R,B,C,bits)
    count = N + R*B
    answer = budget(t,p,s,count,bits,j,lam,width)
    if answer is None:
        return None
    q, top = answer
    return dict(shape=[R,B,C], bits=bits, J=j, rank_cap=ch[0], rotated_rows=count,
                free_rank_tail_ha=ch[1], joint_reshuffle_tail_ha=ch[2],
                required_chemistry_bounds_pass=max(ch[1:]) <= .020,
                fixed_T=t, scored_Q=q, inner_temp=it, largest_ANGLE_T_forward=top,
                largest_ANGLE_T_forward_at_physical_lambda=budget(t,p,s,count,bits,j,LAM_FLOOR,width)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g10", type=Path, required=True)
    parser.add_argument("--tails", type=Path, required=True)
    parser.add_argument("--lambda-eff", type=float, default=52.)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if not LAM_FLOOR <= a.lambda_eff or not 1 <= a.width <= 128:
        parser.error("invalid scenario normalization or circuit width")
    sys.path.insert(0,str(a.g10/"competition_material/google-verifiable-quantum-circuit-compilation"))
    global SpinFreeData_V1
    from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
    rng = random.Random(3004)
    for _ in range(600):
        r,b = rng.randrange(6,97),rng.randrange(11,77)
        c,bits = rng.randrange(1,min(40,b)+1),rng.choice(BITS)
        if prep(r,b,c,bits) != official(r,b,c,bits):
            raise AssertionError((r,b,c,bits,prep(r,b,c,bits),official(r,b,c,bits)))
    with np.load(a.tails,allow_pickle=False) as t:
        tails = [t[k] for k in ("chemist_psd","antisymmetric","symmetric")]
    counters = {(b,j,f):[0,None,None] for b in BITS for j in BATCHES for f in BANDS}
    geometric = 0
    best_trade = {}
    for R in range(6,97):
        for B in range(11,77):
            count = N+R*B
            for C in range(1,min(B,40)+1):
                ch = chemistry(tails,R,B,C)
                if max(ch[1:]) > .020:
                    continue
                geometric += 1
                for b in BITS:
                    t,p,s,_ = prep(R,B,C,b)
                    for j in BATCHES:
                        answer = budget(t,p,s,count,b,j,a.lambda_eff,a.width)
                        if answer is None:
                            continue
                        q, cap = answer
                        key = (b, j, ch[0])
                        desc = (cap, -count, -t, R, B, C)
                        if cap>=1000 and (key not in best_trade or desc > best_trade[key]):
                            best_trade[key] = desc
                        for f in BANDS:
                            if cap < f:
                                break
                            acc = counters[b,j,f]
                            acc[0] += 1
                            rank_score = (ch[0], cap, -count, R, B, C)
                            atom_score = (R*B, cap, ch[0], R, B, C)
                            if acc[1] is None or rank_score > acc[1]:
                                acc[1] = rank_score
                            if acc[2] is None or atom_score > acc[2]:
                                acc[2] = atom_score
    def output(row,b,j):
        if row is None:
            return None
        r,B,c = row[-3:]
        return card(r,B,c,b,j,a.lambda_eff,a.width,chemistry(tails,r,B,c))
    scenario = [dict(bits=b,J=j,angle_T_forward=f,matching_shape_count=v[0],
                     max_rank=output(v[1],b,j),max_atoms=output(v[2],b,j))
                for (b,j,f),v in counters.items()]
    watch = [card(*s,b,j,a.lambda_eff,a.width,chemistry(tails,*s))
             for s in WATCH for b in BITS for j in BATCHES]
    doc = dict(scope=__doc__, shape_box=dict(R=[6,96],B=[11,76],C="1..min(B,40)"),
               lambda_eff=a.lambda_eff, ANGLE_width=a.width, target=TARGET,
               geometric_shapes=geometric, exact_preparation_cost_sample_checks=600,
               scenarios=scenario, selected_controls=[r for r in watch if r is not None])
    a.out.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    for x in scenario:
        if x["J"] == 5 and x["angle_T_forward"] >= 1500:
            s = x["max_rank"]
            print(x["bits"], x["angle_T_forward"], x["matching_shape_count"],
                  None if s is None else (s["shape"],s["rank_cap"],s["largest_ANGLE_T_forward"]))


if __name__ == "__main__":
    main()


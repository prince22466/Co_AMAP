"""Explore compact FeMoCo stack regimes outside the earlier neighboring shape scan."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from dfthcsos.verify import heuristic_costs
from envelope import chemistry, prep, LAM_FLOOR, TARGET
from compact_lookup_frontier import dfs_dims


def cases():
    # Earlier precision scan R<=54, B>=17, RB 500..800. This intentionally explores
    # broader compact shapes, including b-width thresholds B=8/9 and B=32/33.
    for r in range(8,171):
        for b in range(6,66):
            if not 450 <= r*b <= 1100:
                continue
            for c in range(math.ceil(290/r), min(b,450//r)+1):
                yield r,b,c


def official(shape, bits):
    t,p,s,it = prep(*shape,bits)
    h = heuristic_costs(76,*shape,bits)
    assert (t,p,s,it) == (h["toffoli"],h["persistent_qubits"],h["temporary_qubits"],
                         h["inner_state_prep_temporary_qubits"])


def layout_width(n,bits,j):
    return min(dfs_dims(n,j*bits,l,k)[0] for l in (4,5,6)
               for k in (0,1,2) if n>=l+k)


def card(shape,bits,lam,lookup):
    r,b,c = shape
    t,p,s,it = prep(*shape,bits)
    address = (76+r*b-1).bit_length()
    best = None
    for j in (5,8):
        aq = layout_width(address,bits,j)
        if aq>128:
            continue
        q = p+j*bits+max(s,aq-address-j*bits)
        objective = (t+2*lookup)*q*lam
        rec = dict(shape=list(shape),R_times_B=r*b,R_times_C=r*c,bits=bits,J=j,
                   compiler_width=aq,scored_Q=q,fixed_T=t,inner_temp=it,
                   lambda_scenario=lam,lookup_scenario=lookup,cost=objective,
                   cap=math.floor((TARGET/(lam*q)-t)/2),
                   largest_lambda_at_lookup=TARGET/((t+2*lookup)*q))
        if best is None or objective < best["cost"]:
            best = rec
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tails",type=Path); p.add_argument("out",type=Path); a=p.parse_args()
    dat= np.load(a.tails,allow_pickle=False)
    tails= [dat[k] for k in ("chemist_psd","antisymmetric","symmetric")]
    seen = list(cases())
    eligible = {shape: max(chemistry(tails,*shape)[1:]) for shape in seen}
    eligible = {shape: err for shape,err in eligible.items() if err<=.020}
    strata = dict(earlier=lambda r,b,c: r<=54 and 17<=b<=48 and 500<=r*b<=800,
                  narrower=lambda r,b,c: r>=55 and b<=16,
                  wide=lambda r,b,c: b>=33)
    top=[]
    for label,valid in strata.items():
        subset=[s for s in eligible if valid(*s)]
        for bits in (6,7,8):
            for lam in (52.,LAM_FLOOR):
                for lookup in (1100,1300):
                    fits = [row for s in subset if (row:=card(s,bits,lam,lookup)) is not None]
                    ok = [row for row in fits if row["cost"]<=TARGET]
                    best=[]
                    for sort in (lambda x:(x["cost"],-x["R_times_C"]),
                                 lambda x:(-x["R_times_C"],x["cost"]),
                                 lambda x:(-x["R_times_B"],x["cost"])):
                        if len(best)>0 and not ok:
                            break
                        rec = min(ok if ok else fits,key=sort)
                        s=tuple(rec["shape"]); official(s,bits); rec["chemistry_lower_bound"]=eligible[s]
                        best.append(rec)
                    address = []
                    for n in (10,11):
                        rows = [z for z in ok if (75+z["R_times_B"]).bit_length()==n]
                        max_rank = min(rows,key=lambda z:(-z["R_times_C"],z["cost"])) if rows else None
                        if max_rank is not None:
                            official(tuple(max_rank["shape"]),bits)
                        address.append(dict(bits=n,inside=len(rows),max_rank=max_rank))
                    top.append(dict(stratum=label,bits=bits,lambda_scenario=lam,lookup_scenario=lookup,
                                    shapes=len(subset),layout_eligible=len(fits),inside=len(ok),top=best,
                                    by_address_width=address))
    control= [card((20,b,15),bits,52,1100) for b in (31,32,33,34) for bits in (6,7,8)]
    receipt=dict(scope=__doc__, shape_range="8<=R<=170; 6<=B<=65; 450<=R*B<=1100; 290<=R*C<=450; C<=B",
                 shapes=len(seen),passing_necessary_chemistry=len(eligible),target=TARGET,
                 fixed_tails_sha256=hashlib.sha256(a.tails.read_bytes()).hexdigest(),
                 controls=control,scenarios=top)
    text=json.dumps({k:v for k,v in receipt.items() if k!="scenarios"},indent=2,allow_nan=False)
    cards=",\n".join("    "+json.dumps(row,separators=(",",":"),allow_nan=False) for row in top)
    a.out.write_text(text[:-2]+',\n  "scenarios": [\n'+cards+"\n  ]\n}\n")
    assert json.loads(a.out.read_text()) == receipt
    for x in top:
        if x["lambda_scenario"] == 52.:
            print(x["stratum"],x["bits"],x["lookup_scenario"],x["inside"],
                  [(z["shape"],z["J"],z["cap"],round(z["cost"]/1e6,3)) for z in x["top"]])


if __name__ == "__main__":
    main()

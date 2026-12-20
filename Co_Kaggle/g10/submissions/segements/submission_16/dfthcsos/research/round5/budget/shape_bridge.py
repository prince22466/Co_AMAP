"""Finite FeMoCo b5–b6 geometry choices with a calibrated static lookup proxy.

The proxy transfers T/pass per address from two observed failed-chemistry
controls at the same precision and batch width. The best observed rate is
the optimistic matched transfer, not a lower bound. Comparisons label
numerical chemistry as necessary-only and do not score any decomposition.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from envelope import TARGET, LAM_FLOOR, prep, chemistry, budget


def choose(tails, obs, lambdas):
    n=76
    data={}
    for o in obs:
        bits=o["bits"]
        for r in o["best_gauged_per_method_and_batch"]:
            j=r["J"]
            k=(bits,j)
            sample=(r["angle_T_pass"]/o["rows"],o["input"],r["method"])
            if k not in data: data[k]=[]
            data[k].append(sample)
    rates={k: min(v) for k,v in data.items()}
    counters={(b,lam,price):dict(count=0,rank=None,joint=None,nearest_joint=None,best_numerical_gap_ha=None)
              for b,j in rates for lam in lambdas for price in ("calibrated","1000","1250","1500")}
    best_records={}
    for b in sorted({k[0] for k in rates}):
        js=sorted(j for bb,j in rates if bb==b)
        for R in range(10,73):
            for B in range(22,31):
                count=n+R*B
                for C in range(8,B+1):
                    rank, free, reshuffle=chemistry(tails,R,B,C)
                    if max(free,reshuffle)>.020: continue
                    t,p,s,it=prep(R,B,C,b)
                    for lam in lambdas:
                        for price in ("calibrated","1000","1250","1500"):
                            options=[]
                            for j in js:
                                qcap=budget(t,p,s,count,b,j,lam,128)
                                if qcap is None: continue
                                q,cap=qcap
                                r,src,method=rates[b,j]
                                lookup=math.ceil(r*count) if price=="calibrated" else int(price)
                                value=lam*(t+2*lookup)*q
                                options.append((value,-cap,j,q,cap,lookup,src,method))
                            if not options: continue
                            value,_,j,q,cap,lookup,src,method=min(options)
                            c=counters[b,lam,price]
                            row=dict(shape=[R,B,C],bits=b,lambda_eff=lam,rank=rank,atom_slots=R*B,rows_n=count,
                                     ambient_psd_tail=free,reshuffle_tail=reshuffle,fixed_T=t,inner_temp=it,
                                     J=j,Q=q,allowed_lookup_T=cap,proxy_lookup_T=lookup,proxy_score=value,
                                     baseline_model=src,baseline_method=method,
                                     ratio_to_30x_cap=value/TARGET)
                            if rank>=432 and R*B>=600:
                                d=c["nearest_joint"]
                                if d is None or value<d["proxy_score"]: c["nearest_joint"]=row
                            if value>TARGET: continue
                            c["count"]+=1
                            d=c["rank"]
                            if d is None or (rank,-value)>(d["rank"],-d["proxy_score"]): c["rank"]=row
                            d=c["joint"]
                            # Similar shape floor versus the R24 reference (600 atoms, rank 432).
                            if rank>=432 and R*B>=600 and (d is None or value<d["proxy_score"]):
                                c["joint"]=row
    for entry in counters.values():
        for r in (v for k,v in entry.items() if isinstance(v,dict)):
            R,B,C=r["shape"]
            m=SpinFreeData_V1(R,B,C,76,10,r["bits"])
            o,i=m.outer_state_prep_qubit_cost(),m.inner_state_prep_qubit_cost()
            assert r["fixed_T"]==m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations()
            assert r["inner_temp"]==i["temporary"]
            assert r["Q"]==o["persistent"]+i["persistent"]+r["J"]*r["bits"]+max(o["temporary"],i["temporary"],128-(r["rows_n"]-1).bit_length()-r["J"]*r["bits"])
    return dict(scope=__doc__,shape_box={"R":[10,72],"B":[22,30],"C":"8..B"},samples_by_precision_and_J={f"{b}:{j}":v for (b,j),v in data.items()},
                table=[dict(bits=b,lambda_eff=l,lookup=T,**v) for (b,l,T),v in counters.items()])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tails",type=Path,required=True)
    p.add_argument("--lookup",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with np.load(a.tails,allow_pickle=False) as t:
        tails=[t[k] for k in ("chemist_psd","antisymmetric","symmetric")]
    d=choose(tails,json.loads(a.lookup.read_text()),[LAM_FLOOR,52.,60.])
    a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    for x in d["table"]:
        if x["lookup"] in ("calibrated","1250"):
            row=x["nearest_joint"]
            print(x["bits"],round(x["lambda_eff"],3),x["lookup"],x["count"],None if not row else (row["shape"],row["J"],round(row["ratio_to_30x_cap"],4),row["proxy_lookup_T"],row["allowed_lookup_T"]))

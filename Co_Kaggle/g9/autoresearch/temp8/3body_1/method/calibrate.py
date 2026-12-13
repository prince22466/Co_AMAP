"""Hold out newer poses and test recovery of historical score gains."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from closure import load,side,relax_contacts
from pilot import center
from refit import checks,refit
from relax import relax

def evaluate(task):
    p,old,goal,method,k,output=task
    q=center(p,old)
    if method=="snap":
        step=np.pi/4
        nearest=np.round(q[:,2]/step)*step
        q[:,2]=np.where(abs(q[:,2]-nearest)<=.035,nearest,q[:,2])
    if method=="jitter":
        q+=np.random.default_rng(k+810).normal(0,.026,q.shape)
    if method not in ("fixed","snap"):
        for L in (old+.004,(old+goal)/2,goal):
            q,_,_=relax(center(q,L),L,1000,.24,.25)
    r=refit(center(q,old),old-2e-8,.19)
    row={"n":len(p),"method":method,"start":k,"lp_side":None if r is None else r[0]}
    if r is not None:
        row["v20"]=checks(r[1])
        if all(c["side"] is not None and float(c["side"])<goal-2e-7 for c in row["v20"].values()):
            n=len(p)
            dst=output.parent/f"novel_{n}_{method}_{k}.csv"
            with dst.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,q in enumerate(r[1]):
                    writer.writerow([n*(n-1)//2+i,n,i,*[format(u,".16g") for u in q]])
            row["offer"]=dst.name
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old",type=Path)
    parser.add_argument("held_out",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--easy",action="store_true")
    args=parser.parse_args()
    base=load(args.old); reference=load(args.held_out)
    # Prespecified to include both small and medium sizes, plus small and
    # large improvement regimes. Only the newer certificate side is used.
    cases=(10,27,38,67) if args.easy else (11,28,50,69,106,108,155,178)
    jobs=[]
    certs={}
    for n in cases:
        if n not in base or n not in reference:continue
        old,goal=side(base[n]),side(reference[n])
        if old<=goal+.0005:continue
        older=checks(relax_contacts(base[n]))
        newer=checks(relax_contacts(reference[n]))
        if any(c["side"] is None for c in [*older.values(),*newer.values()]):continue
        certs[n]={"old":old,"held_out":goal,"old_v20":older,"held_out_v20":newer}
        jobs.extend((base[n],old,goal,m,k,args.output) for m,k in
                    [("fixed",0),("snap",0),("direct",0),*[("jitter",i) for i in range(6)]])
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(evaluate,jobs))
    for row in rows:
        rec=certs[row["n"]]
        score=row.get("v20",{})
        if not score or any(c["side"] is None for c in score.values()):
            continue
        L=max(float(c["side"]) for c in score.values())
        row["recovered_fraction"]=(rec["old"]-L)/(rec["old"]-rec["held_out"])
        row["recovered_90_percent"]=row["recovered_fraction"]>=.90
    args.output.write_text(json.dumps({"reference_cases":certs,"runs":rows},indent=2)+"\n")

if __name__=="__main__":
    main()

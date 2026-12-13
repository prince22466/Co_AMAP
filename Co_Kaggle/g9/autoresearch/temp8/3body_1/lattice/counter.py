"""Generate opposing lattice phases without using an incumbent donor."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import numpy as np
from mobile import selection
from pilot import center,valid_box
from refit import checks,refit

def lattice(side,angle,px,py):
    lim=int(np.ceil(side/np.sqrt(2)))+2
    ij=np.array(list(product(range(-lim,lim+1),repeat=2)),float)
    cos,sin=np.cos(angle),np.sin(angle)
    rot=np.array([[cos,sin],[-sin,cos]])
    xy=(ij+[px,py])@rot+side/2
    p=np.c_[xy,np.full(len(xy),angle)]
    return p[valid_box(p,side,0.)]

def trial(job):
    side,theta,slack=job
    phase=(0.,.25,.5,.75)
    # Opposite rotations allow interface topology to change freely;
    # neither region owns a fixed side of the container.
    p=[lattice(side,theta,*s) for s in product(phase,repeat=2)]
    q=[lattice(side,-theta,*s) for s in product(phase,repeat=2)]
    best=(0,0)
    layout=None
    for i,j in product(range(len(p)),range(len(q))):
        x,l=selection(p[i],q[j],slack)
        weight=(len(x),min(l,len(x)-l))
        if weight>best:
            best=weight
            layout=x
            indices=[i,j]
    return {"side":side,"theta":theta,"slack":slack,"samples":len(p)*len(q),
            "best":best[0],"minority_lattice_count":best[1],"phase_indices":indices},layout

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    args.output.mkdir()
    specs=list(product((15.9997,17.9847),(.003,.012,.025,.048,.075,.11,.17,.24,.31,.40,.52,.65,.76),(0.,.027,.075)))
    targets={15.9997:242,17.9847:309}
    all_rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for index,(row,squares) in enumerate(pool.map(trial,specs)):
            # Save the strongest soft starts for a separate count-matched
            # refit; strict candidates still need all parser checks.
            if row["best"]>=targets[row["side"]]:
                name=f"seed_{index:03d}.npy"
                np.save(args.output/name,squares)
                row["layout"]=name
                if row["slack"]==0:
                    out=refit(center(squares,row["side"]),row["side"],.06)
                    if out is not None:
                        proof=checks(out[1])
                        row["v20"]=proof
                        n=len(squares)
                        if all(r["side"] is not None and float(r["side"])<row["side"] for r in proof.values()):
                            dst=args.output/f"offer_{index:03d}.csv"
                            with dst.open("w",newline="") as stream:
                                w=csv.writer(stream)
                                w.writerow(("id","n","square_id","x","y","angle"))
                                w.writerows([n*(n-1)//2+i,n,i,*[format(u,".16g") for u in pose]]
                                            for i,pose in enumerate(out[1]))
                            row["offer"]=dst.name
            all_rows.append(row)
    (args.output/"receipt.json").write_text(json.dumps(all_rows,indent=2)+"\n")

if __name__=="__main__":
    main()

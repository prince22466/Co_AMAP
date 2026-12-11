"""Use independent integer frame thicknesses on the two axes of each donor."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from closure import load,side,PAD,STOP,relax_contacts
from pilot import half
from refit import checks

def extents(p):
    h=half(p[:,2,None])
    bottom=(p[:,:2]-h).min(axis=0)
    return ((p[:,:2]+h).max(axis=0)-bottom)+PAD, bottom

def construct(p,w,h,i,j,bottom):
    core=p.copy()
    core[:,:2]-=bottom
    right=[[w+x+.5,y+.5,0.] for x in range(i) for y in range(math.floor(h))]
    top=[[x+.5,h+y+.5,0.] for x in range(math.floor(w)) for y in range(j)]
    corner=[[w+x+.5,h+y+.5,0.] for x in range(i) for y in range(j)]
    return np.r_[core,np.array(right+top+corner).reshape(-1,3)]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    p=load(args.baseline)
    old={n:min(side(p[n]) if n in p else 1000,1+math.isqrt(n-1)) for n in range(1,STOP+1)}
    wins={}
    states=0
    for n,s in p.items():
        (w,h),b=extents(s)
        a,c=math.floor(w),math.floor(h)
        for i in range(math.floor(33-w)+1):
            for j in range(math.floor(33-h)+1):
                if i==j:
                    continue
                capacity=min(n+i*c+j*a+i*j,STOP)
                L=max(w+i,h+j)
                states+=1
                first=max(1,int(math.floor((L-1)**2))+1)
                for k in range(first,capacity+1):
                    if L<old[k]-2e-7 and (k not in wins or L<wins[k][0]):
                        wins[k]=(L,n,w,h,i,j,b)
    offers=[]
    for k,(L,s,w,h,i,j,b) in sorted(wins.items()):
        q=relax_contacts(construct(p[s],w,h,i,j,b)[:k])
        evaluation=checks(q)
        if all(r["side"] is not None and float(r["side"])<old[k]-1e-8 for r in evaluation.values()):
            with (args.output/f"offer_{k}.csv").open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for z,row in enumerate(q):
                    writer.writerow([k*(k-1)//2+z,k,z,*[format(u,".16g") for u in row]])
            offers.append(dict(n=k,seed=s,ops=(i,j),L=L,checks=evaluation))
    receipt=dict(states=states,modeled_wins=len(wins),offers=offers)
    (args.output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(states,len(wins),len(offers))

if __name__=="__main__":
    main()

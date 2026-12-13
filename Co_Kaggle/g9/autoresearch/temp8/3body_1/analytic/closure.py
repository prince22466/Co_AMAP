"""Find new layouts by composing count lifts rather than searching tile poses."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
from pilot import center,half
from refit import checks

# Keep clearance positive even after float CSV transport and subdivisions.
PAD=2e-8
STOP=1000

def load(path):
    layouts={}
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            n=int(r["n"])
            layouts.setdefault(n,[]).append([float(r[k]) for k in ("x","y","angle")])
    assert all(n==len(p) for n,p in layouts.items())
    return {n: np.array(p) for n,p in layouts.items()}

def side(p):
    h=half(p[:,2,None])
    return float(((p[:,:2]+h).max(axis=0)-(p[:,:2]-h).min(axis=0)).max())

def relax_contacts(p):
    # The metric can reject exact contacts as undecidable. Dilating center
    # differences preserves any existing separating axis, leaves unit sizes
    # unchanged, and provides clearance for all saved parser paths.
    q=p.copy()
    q[:,:2]*=1.0+1e-10
    return q

def transitions(n,L):
    # Integer frames around the padded side. An empty half-open gap of
    # PAD at the seam is part of the promised bounding length.
    k=math.floor(L)
    for t in range(1,33):
        n1=n+t*(2*k+t)
        L1=L+t+PAD
        if n1>STOP or L1>33:
            break
        yield n1,L1,("F",t)
    for t in range(2,math.isqrt(STOP//n)+1):
        L1=(t+(t-1)*PAD)*L
        if L1<=33:
            yield n*t*t,L1,("S",t)

def plan(layouts,depth=4):
    initial={n:side(p) for n,p in layouts.items()}
    old={n:min(initial.get(n,1000),1+math.isqrt(n-1)) for n in range(1,STOP+1)}
    states={(n,L+PAD):(n,[]) for n,L in initial.items()}
    wins={}
    reached=0
    for level in range(depth):
        frontier={}
        for (n,L),(seed,ops) in states.items():
            for n1,L1,op in transitions(n,L):
                # Width-bin beam pruning: this can miss paths whose
                # future scaled floor differs within the same bin.
                key=n1,math.floor(L1)
                if key not in frontier or L1<frontier[key][0]:
                    frontier[key]=(L1,seed,ops+[op])
        states={(n,L):(s,seq) for (n,_),(L,s,seq) in frontier.items()}
        reached+=len(states)
        for (n,L),(s,seq) in states.items():
            first=max(1,int(math.floor((L-1)**2))+1)
            for m in range(first,n+1):
                if L<old[m]-2e-7 and (m not in wins or L<wins[m][0]):
                    wins[m]=(L,s,seq)
    return old,wins,reached

def construct(p,ops):
    L=side(p)+PAD
    p=center(p,L)
    for type_,k in ops:
        if type_=="F":
            t=math.floor(L)
            s=L+PAD
            q=[[s+i+.5,j+.5,0.] for i in range(k) for j in range(t)]
            q+=[[i+.5,s+j+.5,0.] for i in range(t) for j in range(k)]
            q+=[[s+i+.5,s+j+.5,0.] for i in range(k) for j in range(k)]
            p=np.r_[p,np.array(q)]
            L=s+k
        else:
            scale=k+(k-1)*PAD
            p=p.copy()
            p[:,:2]*=scale
            steps=np.arange(k)*(1+PAD)-((k-1)*(1+PAD))/2
            chunks=[]
            for x,y,a in p:
                cos,sin=np.cos(a),np.sin(a)
                for i,j in itertools.product(steps,repeat=2):
                    chunks.append([x+i*cos-j*sin,y+i*sin+j*cos,a])
            p=np.array(chunks)
            L*=scale
    return p,L

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    layouts=load(args.baseline)
    old,wins,reached=plan(layouts)
    report={"baseline_sha256":hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
            "steps":4,"states":reached,"modeled_wins":len(wins),"offers":[]}
    for n,(L,s,seq) in sorted(wins.items()):
        p,_=construct(layouts[s],seq)
        p=relax_contacts(p[:n])
        # Verify the exact text that will be written, through all transports.
        cert=checks(p)
        if all(r["side"] is not None and float(r["side"])<old[n]-1e-8 for r in cert.values()):
            dst=args.output/f"offer_{n}.csv"
            with dst.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("id","n","square_id","x","y","angle"))
                for i,q in enumerate(p):
                    writer.writerow([n*(n-1)//2+i,n,i,*[format(u,".16g") for u in q]])
            report["offers"].append(dict(n=n,seed=s,ops=seq,estimated_side=L,checks=cert))
    report["gain_floor"]=sum((old[r["n"]]-max(float(c["side"]) for c in r["checks"].values()))/math.sqrt(r["n"]) for r in report["offers"])
    (args.output/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:v if k!="offers" else len(v) for k,v in report.items()})

if __name__=="__main__":
    main()

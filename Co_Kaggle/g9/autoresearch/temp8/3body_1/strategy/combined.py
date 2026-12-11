"""Audit projected multi-seed frame gains without double-counting target sizes."""
import argparse
import hashlib
from html.parser import HTMLParser
import itertools
import json
import math
from pathlib import Path
import numpy as np
from closure import load,side

class Frontier(HTMLParser):
    def __init__(self):
        super().__init__()
        self.records={}
        self.n=None
    def handle_starttag(self,tag,attributes):
        attributes=dict(attributes)
        if tag=="tr" and "data-n" in attributes:
            self.n=int(attributes["data-n"])
            self.records[self.n]=[]
        elif tag=="td" and self.n is not None:
            self.records[self.n].append(attributes.get("data-value"))
    def handle_endtag(self,tag):
        if tag=="tr":
            self.n=None

def frames(base,n,L):
    delta=np.zeros(1001)
    prev=0
    for t in range(int(33-L)):
        upto=min(1000,n+t*(2*math.floor(L)+t))
        ix=np.arange(prev+1,upto+1)
        delta[ix]=np.maximum(0,(base[ix]-L-t)/np.sqrt(ix))
        prev=upto
    return delta

def combine(gains,k):
    # For 1 and 2, evaluate the entire input; for 3, cap combinations to
    # the 50 strongest single seeds (not a globally exhaustive bound).
    m=gains.sum(axis=1)
    ids=np.argsort(m)[::-1]
    if k==1:return float(m[ids[0]]),[int(ids[0])]
    if k==3:ids=ids[:50]
    g=gains[ids]
    best=0.
    chosen=[]
    for prefix in itertools.combinations(range(len(g)),k-1):
        a,b=prefix[-1]+1,len(g)
        if a==b:continue
        wins=np.maximum.reduce(g[list(prefix)],axis=0)
        totals=np.maximum(g[a:b],wins).sum(axis=1)
        j=totals.argmax()
        if totals[j]>best:
            best=float(totals[j])
            chosen=[int(ids[i]) for i in [*prefix,a+int(j)]]
    return best,chosen

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("frontier",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    p=load(args.baseline)
    old=np.array([0]+[min(side(p[n]) if n in p else math.inf,1+math.isqrt(n-1)) for n in range(1,1001)])
    f=Frontier()
    f.feed(args.frontier.read_text())
    assert set(f.records)==set(range(1,325)) and all(len(r)==10 for r in f.records.values())
    scenarios=[]
    for subset in ("numeric_bounds_only","reported_family_filter","complement"):
        for decrease in (.003,.005,.01,.02):
            choices=[]
            excluded={58,75,94,242,246,250,283,309,312,316,317,318}
            for n,row in f.records.items():
                reported_deficits={k*k-d for k in range(5,19) for d in (3,4,5)}
                if subset!="numeric_bounds_only" and n in reported_deficits:
                    continue
                if subset=="complement" and n in excluded:
                    continue
                try:
                    lower=max(float(row[7]),math.sqrt(n))
                except (TypeError,ValueError):
                    lower=math.sqrt(n)
                # Clip the requested improvement to the recorded verified
                # lower bound. No claim that this bound can be achieved.
                L=max(lower,float(old[n])-decrease)
                if L<old[n]-1e-8:
                    choices.append((n,L,frames(old,n,L)))
            gains=np.array([x[2] for x in choices])
            options=[]
            for k in (1,2,3):
                gain,ids=combine(gains,k)
                g=np.maximum.reduce(gains[ids],axis=0)
                options.append({"k":k,"gain":gain,"count":int((g>1e-8).sum()),
                                "seeds":[{"n":choices[i][0],"L":choices[i][1],
                                          "alone":float(gains[i].sum())} for i in ids]})
            scenarios.append(dict(subset=subset,max_reduction=decrease,options=options))
    args.output.write_text(json.dumps({"frontier_sha256":hashlib.sha256(args.frontier.read_bytes()).hexdigest(),
                                      "scenarios":scenarios},indent=2)+"\n")

if __name__=="__main__":
    main()

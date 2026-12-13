"""Finite two-tile relay check, not a local solver or target-width claim."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import save_candidates
from .triage import GUARD,cs,pose,routes,sha,physical_walls,hv,clearance
from .report import bank,filtered

TESTS=(('west56_42','run/seed1_2_structured_91.csv',56,42),
       ('right45_30','advance_run/cycle7_structured_91.csv',45,30),
       ('near7_80','continuation_run/cycle4_structured_91.csv',7,80),
       ('near72_80','continuation_run/cycle4_structured_91.csv',72,80))

def part(q,held,M,L):
    v=np.max(abs(M[:,:2]),axis=1)+hv(M)<L/2
    P=M[v]
    W=[]
    for j in range(0,len(P),700):
        s=P[j:j+700]
        f,G=clearance(q,held,s)
        W.extend((r,float(a)) for r,a in zip(s,f) if a>GUARD)
    return W

def prep(q,i,j,output,tag):
    name=f'{tag}_91.csv'
    save_candidates(output/name,{91:[tuple(repr(float(t)) for t in s) for s in q]})
    w=routes(output/name)
    if any(v[2] is None for v in w.values()):return None
    return dict(name=name,sha=sha(output/name),four_routes=w,exact_width=max(float(v[2]) for v in w.values()))

def run(root,output):
    R={}
    for role,fn,i,j in TESTS:
        q,raw=pose(root/fn);L=physical_walls(q)+2e-6
        held=[k for k in range(len(q)) if k not in (i,j)]
        G=cs(q,.10,0.)
        relevant=sum(1<<k for k,r in enumerate(G) if i in r[1])
        q_i=filtered(q,G,relevant,i,L,.1)
        if i==56:
            a=np.array([[q[i,0]+.78,q[i,1]-.06,q[i,2]-.10]])
            q_i=np.r_[q_i,a]
        Q=part(q,held,q_i,L)
        bankj=bank(q[i,:2],q[j,2],r=.42,step=.035)
        bankj=np.r_[bankj,bank(q[j,:2],q[j,2],r=.48,step=.06),q[[i,j]]]
        Z=part(q,held,bankj,L)
        base=[sum(x[0]==a for x in G) for a in range(2)]
        base0=[sum(x[0]==a for x in cs(q,0.)) for a in range(2)]
        count=0;good=0;best=None;E=[]
        for a,x in Q:
            if not Z:break
            P=np.asarray([u for u,v in Z]);g,gg=clearance(a.reshape(1,3),[0],P)
            for k in np.flatnonzero(g>GUARD):
                b,y=Z[k]
                count+=1
                QP=q.copy();QP[i]=a;QP[j]=b
                sets=[sum(x[0]==c for x in cs(QP,.10,0.)) for c in range(2)]
                s0=[sum(x[0]==c for x in cs(QP,0.)) for c in range(2)]
                if sum(sets)>=sum(base) or any(t>v for t,v in zip(sets,base)): continue
                good+=1
                r=(sum(sets),sum(s0),max(sets),-min(x,y,float(g[k])))
                if best is None or r<best[0]:best=(r,QP,sets,s0)
        W=None
        if best:
            key,Qbest,H,G0=best
            W=prep(Qbest,i,j,output,role)
            if W:W.update(change_i=(Qbest[i]-q[i]).tolist(),change_j=(Qbest[j]-q[j]).tolist(),actual_bearing_core_count=G0,robust_core_count=H)
        R[role]=dict(path=fn,labels=[i,j],width=L,source_robust_core_counts=base,source_current_core_counts=base0,
                     free_gate_options=len(Q),free_return_options=len(Z),compatible_pairs=count,
                     decreases_robust_core_count=good,best_verified=W,
                     scope='finite atlas near source width, not actual target width')
        print(role,R[role],flush=True)
        (output/'relay.json').write_text(json.dumps(R,indent=2)+'\n')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("archive",type=Path);a.add_argument("out",type=Path)
    p=a.parse_args();run(p.archive,p.out)
if __name__=='__main__':main()

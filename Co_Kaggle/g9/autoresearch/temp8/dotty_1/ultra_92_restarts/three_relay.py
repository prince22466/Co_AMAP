"""Small finite discrete 3-unit relay around the validated weak-west slot."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from .triage import cs,pose,physical_walls,clearance,GUARD
from .relay import part,prep
from .report import bank,filtered

def mkbank(q,U,i,held,L,limit):
    P=np.concatenate([bank(q[j,:2],q[i,2],r=.42,step=.07) for j in U]+[q[U]])
    P=np.unique(P.round(decimals=11),axis=0)
    S=part(q,held,P,L)
    # Retain geometry diversity across all removed centers, offset signs
    # and rotation sectors. These are bounded bank endpoints, not an upper.
    seen={};top=[]
    for p,w in sorted(S,key=lambda item:(-item[1],*item[0])):
        bind=min(U,key=lambda j:float(np.linalg.norm(q[j,:2]-p[:2])))
        dx,dy=p[:2]-q[bind,:2]
        code=(bind,round(dx/.12),round(dy/.12),round(p[2]/.17))
        if code not in seen:
            seen[code]=True;top.append(p)
        if len(top)>=limit:break
    return np.array(top).reshape(-1,3),len(S)

def compatibles(A,B):
    if not len(A) or not len(B):return np.zeros((len(A),len(B)),bool)
    _,g=clearance(A,list(range(len(A))),B)
    return g.T>GUARD

def run(root,output):
    R={}
    src='run/seed1_2_structured_91.csv'
    q,_=pose(root/src);L=physical_walls(q)+2e-6
    pre=cs(q,.10);base=tuple(sum(a==x[0] for x in pre) for a in range(2))
    for k in (87,88,59):
        U=[56,42,k]
        held=[i for i in range(len(q)) if i not in U]
        A=filtered(q,pre,1,56,L,.10)
        A=np.r_[A,np.array([[q[56,0]+.78,q[56,1]-.06,q[56,2]-.10]])]
        A=part(q,held,A,L)
        A=np.array([p for p,w in sorted(A,key=lambda z:-z[1])[:40]]).reshape(-1,3)
        B,b=mkbank(q,U,42,held,L,110);C,c=mkbank(q,U,k,held,L,110)
        AB=compatibles(A,B);AC=compatibles(A,C);BC=compatibles(B,C)
        checks=0;good=None;total=0
        for i,j in zip(*np.where(AB)):
            K=np.flatnonzero(AC[i]&BC[j]);total+=len(K)
            if good or checks>=1200:continue
            for z in K:
                if checks>=1200:break
                checks+=1
                Q=q.copy();Q[U]=[A[i],B[j],C[z]]
                H=cs(Q,.10);counts=[sum(x[0]==a for x in H) for a in range(2)]
                if any(counts):continue
                V=prep(Q,56,42,output,f'west3_{k}')
                if V:
                    good=dict(**V,relative_changes=(Q[U]-q[U]).tolist(),
                              unguarded_core_counts=[sum(x[0]==a for x in cs(Q,0.)) for a in range(2)],
                              guarded_core_counts=counts)
                    break
        R[k]=dict(labels=U,arc_bank=[len(A),len(B),len(C)],raw_individual_return_options=[b,c],checked=checks,
                  pairwise_legal_triangles=total,base_guarded_core_counts=base,goal=good,
                  scope='finite sampled geometry at source width, not target')
        print(k,R[k],flush=True)
        (output/'three_relay.json').write_text(json.dumps(R,indent=2)+'\n')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("archive",type=Path);a.add_argument("out",type=Path)
    p=a.parse_args();run(p.archive,p.out)
if __name__=='__main__':main()

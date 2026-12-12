"""Finite two-region slot triage; archive inputs remain unchanged."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from .triage import (pose,sha,cs,centers,physical_walls,hv,verts,contacts,clearance,
                     slot_tests,routes,signed,GUARD)

NAMES=[
 ('benchmark','continuation_run/cycle13_structured_91.csv'),
 ('near','continuation_run/cycle4_structured_91.csv'),
 ('two_region','advance_run/cycle7_structured_91.csv'),
 ('weak_west','run/seed1_2_structured_91.csv'),
 ('orthogonal_control','run/seed1_2_scrambled_91.csv')]

def bank(origin,reference_angle,r=.96,step=.06):
    t=np.arange(-round(r/step),round(r/step)+1)*step
    X,Y=np.meshgrid(t,t)
    XY=np.c_[X.ravel(),Y.ravel()]
    XY=XY[np.linalg.norm(XY,axis=1)<=r+1e-8]
    ang=np.array([reference_angle-.10,reference_angle,reference_angle+.10,
                 0.,.20,-.20,.40,-.40,math.pi/4])
    return np.c_[np.repeat(XY,len(ang),axis=0)+origin,np.tile(ang,len(XY))]

def filtered(q,S,bits,i,archive_width,tau):
    P=bank(q[i,:2],q[i,2])
    core=centers(q,tau);actual=centers(P,0.)
    W=np.max(abs(P[:,:2]),axis=1)+hv(P)<=archive_width/2
    for z,b in enumerate(S):
        if not (bits>>z)&1:continue
        a,g,_,_=b
        J=[j for j in g if j!=i]
        l=max(q[J,a]-core[J]);u=min(q[J,a]+core[J])
        W&=((P[:,a]+actual<=l-GUARD)|(P[:,a]-actual>=u+GUARD))
    return P[W]

def draft(q,G,A):
    if not A:return None
    K=[i for i,*rest in A];H=[i for i in range(len(q)) if i not in K]
    L=physical_walls(q)+2e-6
    D=[]
    for i,x,y,bits in A:
        P=filtered(q,G,bits,i,L,.1)
        if not len(P):
            D.append(dict(mover=i,individual_trials=0,all=[]));continue
        d=np.linalg.norm(P[:,:2]-q[i,:2],axis=1)
        _,GG=clearance(q,H,P)
        min_gap0=float(GG.min(axis=1).max())
        best_idx=np.argsort(np.sort(GG,axis=1)[:,1])[-6:][::-1]
        opts=[]
        for j in best_idx:
            indices=np.argsort(GG[j])
            opt=indices[0]
            opts.append(dict(delta=(P[j,:2]-q[i,:2]).tolist(),angle=float(P[j,2]),
                             remove=int(H[opt]),raw_gap=float(GG[j,opt]),after_release_gap=float(GG[j,indices[1]])))
        count={}
        for j,r in enumerate(GG):
            ids=np.flatnonzero(r<GUARD)
            if len(ids)!=1 or d[j]<.06:continue
            u=int(H[ids[0]])
            c=count.setdefault(u,[0,0.,0.])
            c[0]+=1;c[1]=max(c[1],float(r[ids[0]]-min_gap0));c[2]=max(c[2],float(d[j]))
        D.append(dict(mover=i,individual_trials=len(P),old_gap=max(min_gap0,-2.),
            unilateral_cheapest_best=opts[0],sole_blocker_move_count=dict(sorted(count.items(),key=lambda z:-z[1][0])),
            all=opts))
    return D

def run(root,output):
    data=json.loads((output/'inventory.json').read_text())
    by={r['path']:r for r in data}
    B,_=pose(root/NAMES[0][1]);C0=contacts(B)
    out={}
    for role,fn in NAMES:
        P,raw=pose(root/fn);R=by[fn];G=cs(P,.1,0.)
        S=R['optimistic_actions']
        x=R.copy()
        x.update(role=role,input_routes=routes(root/fn),
                 contact_differences=[len(contacts(P)-C0),len(C0-contacts(P))],
                 nominal_core_counts=[sum(a==b[0] for b in cs(P,0.)) for a in range(2)])
        assert all(v[2] is not None for v in x['input_routes'].values())
        if S:
            x['slot_tests']=slot_tests(P,S[3],G,.1)
            x['one_more_release']=draft(P,G,S[3])
        out[role]=x
        (output/'geometry_report.json').write_text(json.dumps(out,indent=2)+'\n')
        print(role,R['L'],R['optimistic_actions'],x['contact_differences'],flush=True)
        for z in x['one_more_release']:
            print(z['mover'],z.get('old_gap'),z['individual_trials'],
                  z.get('unilateral_cheapest_best'),z.get('sole_blocker_move_count'),flush=True)
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("archive",type=Path);a.add_argument("out",type=Path)
    p=a.parse_args();run(p.archive,p.out)
if __name__=='__main__':main()

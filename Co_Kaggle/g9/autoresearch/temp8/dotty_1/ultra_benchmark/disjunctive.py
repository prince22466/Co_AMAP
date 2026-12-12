"""Finite-window disjunctive LP for freely switching faces; no newer poses needed."""
import os,sys,time,json,csv,hashlib,math,io
from pathlib import Path
import numpy as np
from scipy.optimize import milp,linprog,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
from scipy.optimize import minimize
import pandas as pd
from autoresearch.common.score_official import verify
from autoresearch.common.geometry import save_candidates
HERE=Path(__file__).parent
PAD=2e-8
O=4.0
def readold():
    with (HERE/'input_s5_n11.csv').open() as f:
        return np.array([[float(r[x]) for x in ('x','y','angle')] for r in csv.DictReader(f)])
def multiroute(p):
    rows=[[format(float(v),'.17g') for v in x] for x in p]
    s=io.StringIO(); w=csv.writer(s);w.writerow(['id','n','square_id','x','y','angle']);n=len(p)
    for k,r in enumerate(rows):w.writerow([n*(n-1)//2+k,n,k,*r])
    t=s.getvalue()
    def parse(t):
        return [tuple(r[k] for k in ('x','y','angle')) for r in csv.DictReader(io.StringIO(t))]
    out={}
    for mode in ('decimal','round_trip','default'):
        raw=t if mode=='decimal' else pd.read_csv(io.StringIO(t),float_precision=None if mode=='default' else 'round_trip').to_csv(index=False)
        _,score,L,why=verify((n,parse(raw)));out[mode]=dict(side=L,score=score,reason=why)
    return out
def solve(seed,angles,radius,polish=None,budget=.55):
    # box-relative centers (0..L); signed normal v enforces (pj-pi) dot v >= h
    n=len(angles); dim=2*n+1; var=dim
    c=np.cos(angles);s=np.sin(angles);h=.5*(np.abs(c)+np.abs(s)); bc=seed[:,:2]
    lo=np.maximum(h[:,None],bc-radius);hi=np.minimum(O-h[:,None],bc+radius)
    if np.any(hi<lo):return None
    cols=[];rows=[];vals=[];lhs=[];rhs=[]
    def row(coeff,b,ub=np.inf):
        r=len(lhs)
        for k,v in coeff:
            if v:cols.append(k);rows.append(r);vals.append(v)
        lhs.append(b);rhs.append(ub)
    for i in range(n):
        for d in (0,1):row([(2*n,1),(2*i+d,-1)],h[i])
    num_ambiguous=0
    for i in range(n):
        for j in range(i):
            az=np.array([angles[i],angles[j],angles[i]+np.pi/2,angles[j]+np.pi/2])
            u0=np.stack([np.cos(az),np.sin(az)],axis=-1);uu=np.r_[u0,-u0]
            uu=uu[np.sort(np.unique(np.round(uu,11),return_index=True,axis=0)[1])]
            a,b=uu.T
            hh=.5*(abs(a*c[i]+b*s[i])+abs(-a*s[i]+b*c[i])+abs(a*c[j]+b*s[j])+abs(-a*s[j]+b*c[j]))+PAD
            dl=lo[j]-hi[i];dh=hi[j]-lo[i]
            wmin=(np.maximum(uu,0)*dl+np.minimum(uu,0)*dh).sum(axis=1)
            wmax=(np.maximum(uu,0)*dh+np.minimum(uu,0)*dl).sum(axis=1)
            if np.any(wmin>=hh):continue
            if polish is None:
                viable=np.where(wmax>=hh-1e-10)[0]
            else:
                viable=[int(np.argmax(uu@(polish[j,:2]-polish[i,:2])-hh))]
            if not len(viable):return None
            if len(viable)>1:
                num_ambiguous+=1
                row([(v,1) for v in range(var,var+len(viable))],1,1)
            for k in viable:
                x,y=uu[k];coef=[(2*j,x),(2*j+1,y),(2*i,-x),(2*i+1,-y)]
                M=0.
                if len(viable)>1:
                    M=max(0.,hh[k]-wmin[k])+1e-10;coef.append((var,-M));var+=1
                row(coef,hh[k]-M)
    A=coo_matrix((vals,(rows,cols)),shape=(len(lhs),var)).tocsc()
    obj=np.zeros(var);obj[2*n]=1
    lower=np.r_[lo.ravel(),0,np.zeros(var-dim)];upper=np.r_[hi.ravel(),O+PAD*4,np.ones(var-dim)]
    typ=np.r_[np.zeros(dim),np.ones(var-dim)]
    res=milp(obj,integrality=typ,bounds=Bounds(lower,upper),constraints=LinearConstraint(A,lhs,rhs),
        options={'time_limit':budget,'mip_rel_gap':0.0,'threads':1})
    if res.x is None:return None
    p=np.c_[res.x[:2*n].reshape(-1,2),angles]
    return (p,float(res.fun),int(res.status),num_ambiguous)
def work(spec):
    (tag,aa,radius)=spec;q=readold();a=np.asarray(aa,dtype=float);first=solve(q,a,radius)
    if first is None:return (tag,None,None)
    p,L,status,amb=first
    refined=solve(q,a,radius,p)
    if refined is None:return (tag,None,None)
    p,L,_,_=refined
    return (tag,dict(L=L,status=status,amb=amb,angle=np.round(np.rad2deg(a),5).tolist(),R=radius),p)
def save(x,stem):
    (HERE/f'{stem}.json').write_text(json.dumps(x,indent=2)+'\n')
def main():
    from concurrent.futures import ProcessPoolExecutor
    q=readold();s5=np.where(abs(q[:,2])>.01,q[4,2],0.);core=np.where(abs(s5)>.01)[0];axis=np.where(abs(s5)<.01)[0]
    jobs=[]
    for rad in (.37,.66):
        for ang in (20,27,34,40,44,48,53,60,67):
            aa=s5.copy();aa[core]=math.radians(ang);jobs.append((f'core-{ang}-{rad}',aa,rad))
        for idx in range(len(s5)):
            for change in (-28,-12,-5,5,12,28):
                b=s5.copy();b[idx]+=math.radians(change)
                jobs.append((f'solo-{idx}-{change}-{rad}',b,rad))
    ctrl=solve(np.array([[.5,.5],[1.68,.56]]),np.array([0.,0.]),.21)
    rec={'method':'joint signed-face disjunctions; center windows and discrete angles','S5_only_sha256':hashlib.sha256((HERE/'input_s5_n11.csv').read_bytes()).hexdigest(),'S5_exact':multiroute(q),'control':multiroute(ctrl[0]),'gate_for_reporting_only':3.878058098250354,'runs':[]}
    best=9.; good=0; poses=[]
    with ProcessPoolExecutor(2,mp_context=__import__('multiprocessing').get_context('spawn')) as pool:
        for (tag,aa,r),(tag2,rr,p) in zip(jobs,pool.map(work,jobs),strict=True):
            if rr is None:rec['runs'].append([tag,None]);continue
            rr['tag']=tag;rec['runs'].append(rr);poses.append((rr['L'],p.copy(),tag))
            if rr['L']<best-1.e-10:
                check=multiroute(p);usable=all(c['side'] is not None for c in check.values())
                if usable:
                    best=rr['L'];rec['best_tag']=tag;rec['three_parser']=check
                    print(tag,round(best,11),flush=True)
                    save_candidates(HERE/'winner11.csv',{11:[[format(v,'.17g') for v in row] for row in p]})
            if len(rec['runs'])%20==0:save(rec,'receipt')
    if poses:
        poses.sort(key=lambda t:(t[0],t[2]));np.savez(HERE/'shortlist.npz',p=np.array([p for l,p,t in poses]),tag=np.array([t for l,p,t in poses]),L=np.array([l for l,p,t in poses]))
    save(rec,'receipt')
if __name__=='__main__':main()

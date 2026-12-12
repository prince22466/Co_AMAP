"""Reproduce the coordinator's n456 numerical *deletion* control; no fit."""
import csv, hashlib, itertools, json, os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
src=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
with src.open() as f:
    A=np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(f) if r['n']=='456'])
N=len(A); assert N==456
theta=A[:,2]
half=.5*(abs(np.cos(theta))+abs(np.sin(theta)))
lo=(A[:,:2]-half[:,None]).min(axis=0)
hi=(A[:,:2]+half[:,None]).max(axis=0)
L=max(hi-lo); A[:,:2]-=(hi+lo)/2
raw=cKDTree(A[:,:2]).query_pairs(1.7,output_type='ndarray')
p,q=raw[np.lexsort((raw[:,1],raw[:,0]))].T
ang=np.column_stack([theta[p],theta[p]+np.pi/2,theta[q],theta[q]+np.pi/2])
norms=np.stack([np.cos(ang),np.sin(ang)],axis=-1)
d=np.einsum('iab,ib->ia',norms,A[q,:2]-A[p,:2])
ix=np.argmax(abs(d),axis=1)
i=np.arange(len(p)); Z=norms[i,ix]*np.sign(d[i,ix,None])
h=.5*(1+abs(np.cos(theta[p]-theta[q]))+abs(np.sin(theta[p]-theta[q])))
keep=abs(d[i,ix])-h<.2
p,q,Z,h=p[keep],q[keep],Z[keep],h[keep]
R=np.arange(len(p)); Q=np.arange(4*N); nodes=np.tile(np.repeat(np.arange(N),2),2)
w=np.tile(np.arange(2*N),2)
i=np.r_[R.repeat(4),len(p)+Q,len(p)+Q]
j=np.r_[np.c_[2*p,2*p+1,2*q,2*q+1].ravel(),w,np.full(len(Q),2*N)]
v=np.r_[np.c_[Z,-Z].ravel(),np.repeat([1.,-1.],2*N),np.full(len(Q),-.5)]
C=coo_matrix((v,(i,j)),shape=(len(p)+len(Q),2*N+1)).tocsr()
b=np.r_[-h,-half[nodes]]; cost=np.r_[np.zeros(2*N),1.]
B=[(x-.05,x+.05) for x in A[:,:2].ravel()]+[(0,None)]
pairs=((440,445),(135,149),(434,441),(151,165))
marks=set(itertools.chain(*pairs))
def solve(ids):
    s=np.isin(p,ids)|np.isin(q,ids); z=np.isin(nodes,ids); r=~np.r_[s,z]
    out=linprog(cost,A_ub=C[r],b_ub=b[r],bounds=B,method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    assert out.success, out.message
    return out.fun
w0=solve([]); rows=[]
for comb in itertools.combinations(sorted(marks),4):
    width=solve(comb)
    rows.append({'removed':comb,'hits':sum(bool(set(comb)&set(x)) for x in pairs),'width':width,'benefit':w0-width})
r={str(h):[v for v in rows if v['hits']==h] for h in range(2,5)}
n=int(np.sum(abs((theta-theta[440]+np.pi/4)%(np.pi/2)-np.pi/4)<1e-6))
whole=np.flatnonzero(abs((theta-theta[440]+np.pi/4)%(np.pi/2)-np.pi/4)<1e-6)
out={'S13_width':L,'baseline_LP_width':w0,'supported_pairs':len(p),'centers_window':.05,'table':rows,'whole_grain_count':n,'whole_grain_width':solve(whole),'classification':{k:{'count':len(rr),'above_1e-8':sum(x['benefit']>1e-8 for x in rr),'min':min(x['benefit'] for x in rr),'max':max(x['benefit'] for x in rr)} for k,rr in r.items()}}
print(json.dumps(out,indent=2))

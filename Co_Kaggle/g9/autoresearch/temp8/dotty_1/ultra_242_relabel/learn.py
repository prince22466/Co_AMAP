"""Learn certified no-goods from convex outer SAT infeasibility."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array
from scipy.spatial import cKDTree,ConvexHull
from autoresearch.common.geometry import groups
from .relabel import (
    BASE,V20,L,EPS,around,twist,graph_for,choose,physical,columns,validate)

def clip(W,n,h):
    Z=[]
    for p,q in zip(W,np.roll(W,-1,axis=0)):
        a=float(p@n)-h;b=float(q@n)-h
        if a>=0:Z.append(p)
        if (a>=0)!=(b>=0):Z.append(p+(q-p)*a/(a-b))
    return Z

def relative(P,lo,hi,r):
    n=len(P)
    ij=cKDTree(P[:,:2]).query_pairs(np.sqrt(2)*(1+2*r)+3*EPS,output_type='ndarray')
    i,j=ij.T;U,R=columns(P,(i,j));R-=8*EPS
    X=np.concatenate((U,-U),axis=1)
    l=lo[j]-hi[i];h=hi[j]-lo[i]
    pi=np.minimum(X*l[:,None,:],X*h[:,None,:]).sum(axis=2)
    px=np.maximum(X*l[:,None,:],X*h[:,None,:]).sum(axis=2)
    opt=px>=R[:,None]
    certain=pi>=R[:,None]
    data=[];rhs=[];label=[]
    for k,(i,j) in enumerate(ij):
        if np.any(certain[k]):continue
        L0=l[k];H0=h[k]
        W=np.array([[L0[0],L0[1]],[H0[0],L0[1]],[H0[0],H0[1]],[L0[0],H0[1]]])
        V=[]
        for u in X[k,opt[k]]:
            V.extend(clip(W,u,R[k]))
        if not len(V):
            return None,np.array([i,j],int)
        C=np.asarray(V)
        hull_axes=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        try:
            t=C[ConvexHull(C).vertices]
            a=np.roll(t,-1,axis=0)-t
            a=a[np.linalg.norm(a,axis=1)>1.e-10]
            v=np.c_[a[:,1],-a[:,0]]/np.linalg.norm(a,axis=1)[:,None]
            hull_axes=np.r_[hull_axes,v]
        except Exception:
            pass
        h0=np.max(C@hull_axes.T,axis=0)+8*EPS
        # An inequality already supplied by the independent d-box is
        # redundant for any joint solution.
        hx=np.max(W@hull_axes.T,axis=0)
        use=h0<hx-2*EPS
        for u,c in zip(hull_axes[use],h0[use]):
            data.append(([2*i,2*i+1,2*j,2*j+1],[-u[0],-u[1],u[0],u[1]]))
            rhs.append(c);label.append((i,j))
    i=[];j=[];x=[]
    for k,(a,b) in enumerate(data):
        i.extend([k]*len(a));j.extend(a);x.extend(b)
    rows=coo_array((x,(i,j)),shape=(len(data),2*n)).tocsr()
    return (rows,np.array(rhs,float),np.array(label,int)),None

def proof(P,lo,hi,r):
    G,instant=relative(P,lo,hi,r)
    if instant is not None:
        return instant,dict(reason='no relative orientation choice',support=len(instant))
    A,b,J=G
    if not len(b):return None,dict(reason='outer LP feasible',eps=0.)
    from scipy.sparse import hstack
    BIG=hstack([A,-np.ones((len(b),1))],format='csr')
    L0=lo.ravel();H0=hi.ravel()
    q=linprog(np.r_[np.zeros(len(L0)),1.],A_ub=BIG,b_ub=b,
              bounds=list(zip(L0,H0))+[(0.,None)],method='highs')
    if not q.success:return None,dict(reason='solver',message=str(q.message))
    if q.x[-1]<3e-7:return None,dict(reason='outer LP feasible',eps=float(q.x[-1]))
    w=np.maximum(0.,-q.ineqlin.marginals)
    w[w<1e-10]=0.
    c=np.asarray(A.T@w).ravel()
    gap=float(np.minimum(c*L0,c*H0).sum()-w@b)
    active=np.flatnonzero(w>0.)
    labs=np.unique(J[active].ravel()).astype(int)
    if gap<=1.5e-6:return None,dict(reason='certificate margin low',eps=float(q.x[-1]),margin=gap)
    # This certificate rules out these labels alone with all other
    # positions unrestricted except their individual allowed boxes.
    rows=[]
    for i in active:
        uu=A.getrow(i) if hasattr(A,'getrow') else A[i:i+1]
        rows.append(dict(indices=uu.indices.tolist(),numerics=uu.data.tolist(),rhs=float(b[i]),dual=float(w[i])))
    return labs,dict(reason='certified relaxed SAT conflict',eps=float(q.x[-1]),margin=gap,
                     support=len(labs),rows=rows,labels=labs.tolist())

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('primary',type=Path);a.add_argument('out',type=Path)
    a.add_argument('--rounds',type=int,default=10);args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    b=Path('submission_13.csv')
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D={n:around(np.asarray(p,float),L) for n,p in groups(b) if n in (238,239,240)}
    orig=json.loads((args.primary/'report.json').read_text())
    pool=[r for r in orig['preflight'] if r['mobile_cap']>=242]
    profiles=[]
    for donors,radius in (([240,239],.145),([240,240],.145),([240,239],.085)):
        arr=sorted([p for p in pool if p['donors']==donors and p['radius']==radius],
                   key=lambda z:(-z['nominal_count'],z['uncertain'],-z['mobile_cap']))
        if arr:profiles.append(arr[0])
    R=dict(official=V20,baseline=BASE,width=L,profiles=[])
    for u,x in enumerate(profiles):
        a,b=x['donors'];r=x['radius'];G=graph_for(D[a],twist(D[b],L,x['d4'],x['shift']),L,r)
        n=G[0]['size'][0];P,lo,hi=G[1:4];S=[]
        T=dict(registration=x,attempts=[])
        R['profiles'].append(T)
        for i in range(args.rounds):
            sel,z=choose(n,G,r,242,24200+u*5,cuts=S)
            row=dict(selection=z,iteration=i)
            if sel is not None:
                labs,q=proof(P[sel],lo[sel],hi[sel],r)
                row['outer']=q
                row['chosen_pool_labels']=sel.tolist()
                if labs is not None:
                    bad=tuple(sel[labs].tolist())
                    assert bad not in S
                    S.append(bad)
                else:
                    v,w=physical(P[sel],lo[sel],hi[sel],L,r)
                    row['exact']=w
                    if v is not None:
                        d=out/f'{u}_{i}';d.mkdir(exist_ok=True)
                        row['witness']=validate(d,v,len(v),L)
                    # Search-only tabu: not an exact necessary cut.
                    S.append(tuple(sel.tolist()));row['search_only_tabu']=True
            T['attempts'].append(row)
            (out/'report.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
            print(u,i,row.get('outer',{}).get('reason'),row.get('outer',{}).get('support'),
                  row.get('outer',{}).get('margin'),flush=True)
            if sel is None or 'witness' in row:break
        if T['attempts'] and 'witness' in T['attempts'][-1]:break

if __name__=='__main__':main()

"""Fresh compact FeMoCo dictionary of localized pair tensors and nonlocal cross-linked groups."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,norm
from scipy.sparse import csr_matrix
from dfthcsos.verify import load_inputs,evaluate_words
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime,reconstruct_x
from quantized_pursuit import read_target,quantize

TARGET_SHA='14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Geometry:
    def __init__(self,pair):
        self.pair=pair
        p,q=pair.i,pair.j
        self.n=pair.n
        self.sz=len(p)
        self.P=np.empty((self.n,self.n),int)
        self.P[p,q]=self.P[q,p]=np.arange(len(p))
        self.diag=self.P[np.arange(self.n),np.arange(self.n)]
        self.requires=np.column_stack((np.arange(self.sz),self.diag[p],self.diag[q]))
        self.isdiag=p==q

    def clique(self,E,max_rows,c):
        assert max_rows==29
        # A seven-orbital symmetric clique plus the mandatory e0 slot.
        ds=self.P[np.arange(1,self.n),np.arange(1,self.n)]
        strength=np.sum(E[ds]**2,axis=1)
        seeds=np.argsort(-strength,kind='stable')[:6]+1
        state=[]
        for start in seeds:
            g=[int(start)]
            base=[int(self.diag[0]),int(self.diag[start])]
            for _ in range(6):
                gbest=None
                for a in range(1,self.n):
                    if a in g: continue
                    idx=self.P[a,[a,*g]]
                    mass=(np.square(E[np.ix_(idx,idx)]).sum()
                            +2.*np.square(E[np.ix_(idx,base)]).sum())
                    if gbest is None or mass>gbest[0]:gbest=(mass,a,idx)
                _,a,idx=gbest
                g.append(a);base.extend(idx.tolist())
            ids=np.array(sorted(base))
            item=(positive_gain(E[np.ix_(ids,ids)],c),ids)
            state.append(item)
        return max(state,key=lambda x:x[0])[1]

    def linked(self,E,max_rows,c):
        # Greedily grow an arbitrary residual-coupling subgraph. Every selected
        # pair direction automatically imports any missing endpoint diagonals.
        # The graph groups need not be adjacent or share the same orbital.
        active=[int(self.diag[0])]
        used=np.zeros(self.sz,bool);used[active]=True
        outside_sq=np.einsum("ij,ij->i", E,E)
        dp=np.maximum(np.diag(E),0.)**2
        connected=np.square(E[:,active[0]])
        while len(active)<max_rows:
            own=2.*connected+dp+.03*outside_sq
            score=np.where(used,-np.inf,own)
            start=int(np.argmax(score))
            shortlist=np.argpartition(score,-min(36,len(score)))[-36:]
            best=None
            du=np.where(used,-np.inf,dp)
            ds=np.sort(self.diag[~used[self.diag]])
            if len(ds)>8:ds=ds[np.argsort(-du[ds],kind='stable')[:8]]
            for center in sorted(set([start,*shortlist,*ds])):
                if used[center]: continue
                ext=np.unique(self.requires[center]);ext=ext[~used[ext]]
                if len(active)+len(ext)>max_rows:continue
                patch=E[np.ix_(ext,ext)]
                est=(2*connected[ext].sum()+np.square(patch).sum()+.07*outside_sq[ext].sum())/(len(ext)**.55)
                if best is None or est>best[0]:best=(est,ext)
            if best is None:break
            inc=best[1]
            active.extend(inc.tolist());used[inc]=True
            connected+=np.square(E[:,inc]).sum(axis=1)
        return np.array(sorted(active))

    def linked_ritz(self,E,max_rows,c):
        # Admission by exact positive Ritz energy rather than unsigned cross
        # strength. Include isolated positive points intentionally, even when
        # a large negative residual keeps the absolute cross shortlist busy.
        active=[int(self.diag[0])]
        used=np.zeros(self.sz,bool);used[active]=True
        d=np.diag(E)
        pos=np.maximum(d,0.)
        outside_sq=np.einsum("ij,ij->i", E,E)
        connected=np.square(E[:,active[0]])
        current=positive_gain(E[np.ix_(active,active)],c)
        unscreened=np.argsort(-pos,kind='stable')
        while len(active)<max_rows:
            raw=(2.*connected+.02*outside_sq)*np.where(d>=0.,1.,.35)+pos**2
            score=np.where(used,-np.inf,raw)
            top=np.argpartition(score,-min(20,len(score)))[-20:]
            iso=unscreened[~used[unscreened]][:11]
            pure=self.diag[~used[self.diag]]
            pure=pure[np.argsort(-pos[pure],kind='stable')[:7]]
            best=None
            tested=set()
            for center in sorted(set([*top,*iso,*pure])):
                if used[center]:continue
                ext=np.unique(self.requires[center]);ext=ext[~used[ext]]
                key=tuple(ext)
                if key in tested:continue
                tested.add(key)
                if len(active)+len(ext)>max_rows:continue
                nxt=[*active,*ext]
                val=positive_gain(E[np.ix_(nxt,nxt)],c)
                est=(val-current)/(len(ext)**.40)
                tie=pos[ext].sum()+.01*outside_sq[ext].sum()
                if best is None or (est,tie)>(best[0],best[1]):best=(est,tie,val,ext)
            if best is None:break
            inc=best[3];current=best[2]
            active.extend(inc.tolist());used[inc]=True
            connected+=np.square(E[:,inc]).sum(axis=1)
        return np.array(sorted(active))

    def build(self,idx,width,sign_mode):
        def sign(a,b):
            return 1 if sign_mode=='plus' else (-1)**(a+b)
        p,q=self.pair.i[idx],self.pair.j[idx]
        rows=np.zeros((width,self.n))
        for k,(a,b) in enumerate(zip(p,q,strict=True)):
            if a==b: rows[k,a]=1.
            else: rows[k,a]=2.**-.5; rows[k,b]=sign(a,b)*2.**-.5
        rows[len(idx):,0]=1.
        return rows

def pair_hadamard(t,g):
    """Match disjoint orbital pairs by gain in diagonal row Frobenius energy."""
    d=g.diag
    n=g.n
    a,b=np.tril_indices(n, -1)
    rows=np.einsum("pq,pq->p",t,t)
    delta=rows[g.P[a,b]]-.5*np.square(t[d[a]]-t[d[b]]).sum(axis=1)
    used=set()
    pairs=[]
    for k in np.argsort(-delta,kind='stable'):
        i,j=int(b[k]),int(a[k])
        if delta[k]<=1.e-14:break
        if i not in used and j not in used:
            used.update((i,j));pairs.append((i,j))
    U=np.eye(n)
    for i,j in pairs:
        U[np.ix_([i,j],[i,j])]=np.array([[1.,1.],[1.,-1.]])*2.**-.5
    R=[];I=[];J=[]
    for p,(i,j) in enumerate(zip(g.pair.i,g.pair.j,strict=True)):
        if i==j:
            v=g.pair.feature(U[i])
        else:
            v=(g.pair.feature((U[i]+U[j])*2.**-.5)-g.pair.feature((U[i]-U[j])*2.**-.5))*2.**-.5
        nz=np.flatnonzero(abs(v)>1.e-10)
        R.extend(v[nz]);I.extend([p]*len(nz));J.extend(nz.tolist())
    A=csr_matrix((R,(I,J)),shape=(g.sz,g.sz))
    err=A@A.T-csr_matrix((np.ones(g.sz),(np.arange(g.sz),np.arange(g.sz))),shape=A.shape)
    assert np.max(abs(err.data),initial=0.)<2.e-15
    H=A@(A@t).T
    assert abs(norm(t)-norm(H))<2.e-11
    children={j for _,j in pairs}
    E=np.array([(0,j) for j in range(1,n) if j not in children]+pairs)
    info=dict(rotated_pairs=pairs,proved_pair_representation_orthogonal=True,
              crossgain=float(np.square(H[g.diag]).sum()-rows[g.diag].sum()),
              mode='disjoint Hadamard pairs selected by exact diagonal row-energy gain')
    return H,U,E,info

def positive_gain(x,c):
    ev=np.linalg.eigvalsh(x)[-c:]
    return float(np.square(np.maximum(ev,0.)).sum())

def fit(Y,c):
    m=len(Y)
    eig,Q=eigh(Y,subset_by_index=(max(0,m-c),m-1),check_finite=False)
    k=np.count_nonzero(eig>0.)
    X=np.zeros((m,c))
    if k:X[:,:k]=Q[:,-k:]*np.sqrt(eig[-k:])
    return X,X@X.T

def make(t,g,arm,n_groups,c):
    E=t.copy()
    indices=[]; As=[]
    err=[float(norm(E))]
    for j in range(n_groups):
        ix=g.clique(E,29,c) if arm=='clique' else (g.linked_ritz(E,29,c) if arm=='linked_ritz' else g.linked(E,29,c))
        if len(ix)!=29:raise AssertionError((arm,j,len(ix)))
        a,s=fit(E[np.ix_(ix,ix)],c)
        E[np.ix_(ix,ix)]-=s
        err.append(float(norm(E)))
        indices.append(ix);As.append(a)
    return indices,As,err

def refit(t,inds,As,c,steps):
    E=t.copy()
    As=[a.copy() for a in As]
    for ids,a in zip(inds,As,strict=True):E[np.ix_(ids,ids)]-=a@a.T
    z=[float(norm(E))]
    for i in range(steps):
        order=range(len(As)) if i%2==0 else reversed(range(len(As)))
        for j in order:
            ids=inds[j]
            E[np.ix_(ids,ids)]+=As[j]@As[j].T
            As[j],s=fit(E[np.ix_(ids,ids)],c)
            E[np.ix_(ids,ids)]-=s
        z.append(float(norm(E)))
        assert z[-1]<=z[-2]+5.e-13
    return As,z

def pack(t,g,inds,As,B,C,bits,edges,S,beta,sign_mode,rot):
    src_u=[];src_w=[];ws=[]
    for ids,a in zip(inds,As,strict=True):
        u=g.build(ids,B,sign_mode)@rot
        word,dec=quantize(u,edges,3)
        np.testing.assert_allclose(dec,u,atol=5.e-13,rtol=0.)
        # Fit each analytically chosen packed-column coefficient exactly. The
        # diagonal and pair-polarization dictionary has an invertible chart.
        D=g.pair.feature((dec@rot.T)[:len(ids)])[:,ids]
        w=np.zeros((B,C));w[:len(ids)]=np.linalg.solve(D.T,a)
        F=g.pair.feature(dec@rot.T)
        np.testing.assert_allclose(w.T@F[:,ids],a.T,atol=3.e-12,rtol=0.)
        src_u.append(dec);src_w.append(w);ws.append(word)
    u,w,word=map(np.asarray,(src_u,src_w,ws))
    p=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(beta),Hsym_lower=S[np.tril_indices(g.n)]))
    prim=build_h1_prime(p.ref['h1_thc'],p.S,p.beta_1,p.ref['electrons'],p.W,reconstruct_x(u,w))
    _,U=eigh(prim,check_finite=False)
    # Mixed effective precision only: the official interface still sees one
    # brot for all words. The 2-body codes are exact multiples of 2**(brot-3).
    first,_=quantize(U.T,edges,bits)
    twob=word<<(bits-3)
    actual=np.concatenate((first,twob.reshape(-1,len(edges))))
    raw=evaluate_words(p,actual,edges,bits)
    metrics={k:float(v) if not isinstance(v,(bool,np.bool_)) else bool(v) for k,v in raw.items()}
    for key in metrics:
        if not isinstance(metrics[key],bool) and not np.isfinite(metrics[key]):metrics[key]=None
    return dict(u=u,w=w,bits=np.array(bits),tree_edges=edges,actual=actual,
                words=twob, H1_I=np.array(beta),Hsym_lower=S[np.tril_indices(g.n)]),metrics

def floors(t,ids):
    union=np.unique(np.concatenate(ids))
    abs2=np.square(t)
    observed=np.zeros(t.shape,bool)
    for x in ids: observed[np.ix_(x,x)]=True
    return dict(global_coordinate_union=len(union),
                union_projection_floor_Ha=float(np.sqrt(max(0.,abs2.sum()-abs2[np.ix_(union,union)].sum()))),
                cross_group_support_floor_Ha=float(np.sqrt(abs2[~observed].sum())),
                cross_group_observed_fraction=float(observed.mean()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--groups',nargs='+',type=int,default=[20,42,64])
    p.add_argument('--sweeps',type=int,default=5)
    p.add_argument('--bits',nargs='+',type=int,default=[3,8])
    p.add_argument('--rotate',action='store_true')
    p.add_argument('--channels',type=int,default=15)
    p.add_argument('--arms',nargs='+',choices=['clique','linked','linked_ritz'],default=['clique','linked'])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.s14)==TARGET_SHA
    t,pair,tree=read_target(a.s14)
    orig=load_inputs(a.s14)
    g=Geometry(pair)
    U=np.eye(g.n);coord=dict(mode='original orbital basis')
    if a.rotate:t,U,tree,coord=pair_hadamard(t,g)
    records=dict(s14_sha256=TARGET_SHA,scope=__doc__,input_norm=float(norm(t)),source_beta=float(orig.beta_1),
                 group_candidates=a.groups,W_shape_B=31,channel_count=a.channels,sweeps=a.sweeps,rotated=a.rotate,geometry=coord,results=[])
    for arm in a.arms:
        ids,As,trace=make(t,g,arm,max(a.groups),a.channels)
        for r in a.groups:
            inds=ids[:r]
            aa,refit_trace=refit(t,inds,As[:r],a.channels,a.sweeps)
            fl=floors(t,inds)
            for bits in a.bits:
                arc,metrics=pack(t,g,inds,aa,31,a.channels,bits,tree,orig.S,orig.beta_1,'plus',U)
                assert abs(metrics['error_2']-refit_trace[-1])<2.e-8
                name=f'{arm}-R{r}-b{bits}'
                f=a.out/f'{name}.npz'
                np.savez_compressed(f,**arc)
                item=dict(arm=arm,R=r,bits=bits,artifact_name=f.name,artifact_sha256=sha(f),
                          initial_chemistry=trace[r],metrics=metrics,refit=refit_trace,**fl)
                records['results'].append(item)
                (a.out/'receipt.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
                print(name,json.dumps({k:item[k] for k in ('initial_chemistry','metrics','union_projection_floor_Ha','cross_group_support_floor_Ha')}),flush=True)

if __name__=='__main__':main()

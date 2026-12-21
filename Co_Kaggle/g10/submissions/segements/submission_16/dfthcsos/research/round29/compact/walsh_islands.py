"""Fresh compact FeMoCo charts from coupled residual rays and reusable Walsh islands."""
from __future__ import annotations
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,hadamard,norm,qr
from scipy.sparse.linalg import eigsh
from dfthcsos.verify import load_inputs,evaluate_words
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime,reconstruct_x
from quantized_pursuit import read_target,quantize,fit_block

PIN='14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def tree_order(parts):
    edges=[];owner=[]
    def walk(parts,mark):
        if len(parts)==1:return
        cut=(len(parts)+1)//2
        edges.append((parts[0],parts[cut]));owner.append(mark)
        walk(parts[:cut],mark);walk(parts[cut:],mark)
    walk([p[0] for p in parts],-1)
    for j,p in enumerate(parts):walk(p,j)
    return np.array(edges,int),np.array(owner,int)

class IslandBank:
    def __init__(self,H,pair,block=8):
        n=pair.n
        assert block in (4,8,16) and n%4==0
        # Compare orbitals by exact available off-diagonal coupling energy.
        # Add a weak objective on similarity of diagonal response profiles.
        diag=np.flatnonzero(pair.i==pair.j)
        Z=H[diag]
        w=np.einsum("pq,pq->p",H,H)
        A=np.zeros((n,n));A[pair.i,pair.j]=A[pair.j,pair.i]=w
        np.fill_diagonal(A,0.)
        corr=Z@Z.T/np.maximum(np.sum(Z*Z,axis=1)[:,None]**.5*np.sum(Z*Z,axis=1)[None,:]**.5,1.e-11)
        A=A/max(A.max(),1.e-12)+.15*corr
        db=np.diag(H)[diag]
        parts=[];available=set(range(n))
        while available:
            start=0 if not parts else max(available,key=lambda i:(db[i],-i))
            available.remove(start)
            g=[start]
            for _ in range(min(block-1,len(available))):
                a=max(available,key=lambda i:(A[i,g].mean(),-i))
                available.remove(a);g.append(a)
            parts.append(np.array(g))
        self.parts=parts
        self.edges,self.owner=tree_order(parts)
        self.bank=[]
        for p in parts:
            N=len(p)
            base=np.eye(N);walsh=hadamard(N)/np.sqrt(N)
            q=[*base,*walsh]
            for fam in (base,walsh):
                for i,j in combinations(range(N),2):
                    q.extend(((fam[i]+fam[j])/np.sqrt(2.),(fam[i]-fam[j])/np.sqrt(2.)))
            vv=np.asarray(q)
            # Gauge-normalize the finite-order programs before deduplication.
            h=np.argmax(abs(vv)>1.e-10,axis=1);sg=np.sign(vv[np.arange(len(vv)),h])
            vv*=sg[:,None]
            ix=np.unique(np.round(vv,13),axis=0,return_index=True)[1]
            self.bank.append(vv[np.sort(ix)])
        assert len(self.edges)==n-1

    def snap(self,V,nparts):
        D=[];A=[]
        for p,ws in zip(self.parts,self.bank,strict=True):
            Y=V[:,p]@ws.T
            ii=np.argmax(abs(Y),axis=1)
            alpha=Y[np.arange(len(V)),ii]
            D.append(ws[ii]);A.append(alpha)
        A=np.asarray(A).T
        use=np.zeros_like(A,dtype=bool)
        idx=np.argsort(-abs(A),axis=1,kind='stable')[:,:nparts]
        keep=np.arange(len(V))[:,None]
        use[keep,idx]=True
        res=np.zeros_like(V)
        for k,p in enumerate(self.parts):
            res[:,p]=D[k]*(A[:,k]*use[:,k])[:,None]
        res/=np.maximum(norm(res,axis=1),1.e-30)[:,None]
        assert np.min(norm(res,axis=1))>.99999
        return res

    def word_stats(self,word,u):
        tab=word.reshape(-1,word.shape[-1]);phys=u.reshape(-1,u.shape[-1])
        unique=[]; nonzero=[]
        for k,p in enumerate(self.parts):
            C=tab[:,self.owner==k]
            z=np.any(C!=0,axis=1)
            unique.append(int(len(np.unique(C[z],axis=0))))
            nonzero.append(int(z.sum()))
        supp=(abs(phys)>1.e-10).sum(axis=1)
        return dict(n_nonzero_word_entries=int(np.count_nonzero(tab)),
                    n_entries_by_ascension=int(np.count_nonzero(tab[:,self.owner==-1])),
                    inner_program_unique_by_island=unique,inner_program_uses=nonzero,
                    physical_support_median=float(np.median(supp)),support16_or_more=int((supp>=16).sum()),
                    support32_or_more=int((supp>=32).sum()),max_support=int(supp.max()))

def fixed_mode_starts(E,pair,b,k,seed):
    # The same choices on the same budget are used in each arm. Subsequent
    # residuals differ because earlier group words are genuinely optimized.
    rng=np.random.default_rng(seed)
    vals,V=eigsh(E,k=k,which='LA',tol=3.e-6,maxiter=180,v0=rng.standard_normal(len(E)))
    M=pair.unpack(V.T[::-1])
    out=[]
    cand=[]
    for j,m in enumerate(M):
        a,basis=eigh(m,check_finite=False)
        z=np.argsort(-abs(a),kind='stable')
        if j<2:out.append(basis[:,z[:b]].T)
        cand.extend(basis[:,z[:7]].T)
    dens=np.einsum("i,ipq,iqs->ps",np.maximum(vals[::-1],0.),M,M,optimize=True)
    _,vec=eigh(dens,check_finite=False)
    out.append(vec[:,-b:].T[::-1])
    cand=np.r_[np.asarray(cand),np.eye(pair.n)]
    F=pair.feature(cand)
    FF=F@F.T
    weights=(F@V)*np.sqrt(np.maximum(vals,0.))[None,:]
    piv=[]
    for _ in range(b):
        target=weights.copy();energy=np.diag(FF).copy()
        if piv:
            cross=FF[:,piv]
            coeff=np.linalg.lstsq(FF[np.ix_(piv,piv)],cross.T,rcond=3.e-10)[0].T
            target-=coeff@weights[piv]
            energy-=np.sum(coeff*cross,axis=1)
        q=np.square(target).sum(axis=1)/np.maximum(energy,1.e-12)
        q[energy<1.e-10]=-np.inf
        q[piv]=-np.inf
        piv.append(int(np.argmax(q)))
    out.append(cand[piv])
    return out

def recalc(e,pair,u,c):
    gain,w,x=fit_block(e,pair.feature(u),c)
    xx=np.zeros((c,len(e)));xx[:len(x)]=x
    return float(gain),w,xx

def fit(t,pair,bank,arm,R,B,C,bits,sweeps,modes,seed,max_islands):
    E=t.copy()
    rows=[];words=[];theta=[];cs=[];xs=[]
    for i in range(R):
        opts=fixed_mode_starts(E,pair,B,modes,seed+713*i)
        winner=None
        trace={}
        for j,h in enumerate(opts):
            u0=bank.snap(h,max_islands if j>=2 else max(2,max_islands//2)) if arm=='islands' else h
            ww,u=quantize(u0,bank.edges,bits)
            gain,w,x=recalc(E,pair,u,C)
            sim=float(np.mean(abs(np.sum(h*u,axis=1))))
            trace[str(j)]=[gain,sim]
            if winner is None or gain>winner[0]:winner=(gain,w,x,ww,u,j,sim)
        ga,w,x,ww,u,j,sim=winner
        words.append(ww);theta.append(u);cs.append(w);xs.append(x)
        E-=x.T@x
        item=dict(g=i,offer=j,E2_Ha=float(norm(E)),selected_gain_squared=ga,
                  mean_orbital_abs_overlap=sim,options=trace)
        rows.append(item)
        if i%4==3 or i+1==R: print(arm,'group',i+1,rows[-1]['E2_Ha'],flush=True)
    err=[float(norm(E))]
    for j in range(sweeps):
        for i in range(R) if j%2==0 else reversed(range(R)):
            E+=xs[i].T@xs[i]
            _,cs[i],xs[i]=recalc(E,pair,theta[i],C)
            E-=xs[i].T@xs[i]
        err.append(float(norm(E)))
        assert err[-1]<=err[-2]+5.e-13
    return np.asarray(words),np.asarray(theta),np.asarray(cs),err,rows

def finish(seed_input,word,u,w,bits,edges):
    q=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=seed_input.params['H1_I'],
                        Hsym_lower=seed_input.params['Hsym_lower']))
    prim=build_h1_prime(q.ref['h1_thc'],q.S,q.beta_1,q.ref['electrons'],q.W,reconstruct_x(u,w))
    _,V=eigh(prim,check_finite=False)
    h,_=quantize(V.T,edges,bits)
    actual=np.concatenate((h,word.reshape(-1,len(edges))))
    raw=evaluate_words(q,actual,edges,bits)
    metrics={k:bool(v) if isinstance(v,(bool,np.bool_)) else float(v) if np.isfinite(v) else None for k,v in raw.items()}
    f=q.params
    archive=dict(u=u,w=w,bits=np.array(bits),tree_edges=edges,actual=actual,
                 words=word,H1_I=f['H1_I'],Hsym_lower=f['Hsym_lower'])
    return archive,metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--R',type=int,default=20);p.add_argument('--B',type=int,default=31)
    p.add_argument('--C',type=int,default=15);p.add_argument('--bits',type=int,default=5)
    p.add_argument('--sweeps',type=int,default=4);p.add_argument('--mode-count',type=int,default=8)
    p.add_argument('--island-size',type=int,default=8);p.add_argument('--max-islands',type=int,default=8)
    p.add_argument('--arms',choices=['plain','islands'],nargs='+',default=['plain','islands'])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.s14)==PIN
    t,pair,_=read_target(a.s14)
    origin=load_inputs(a.s14)
    bank=IslandBank(t,pair,a.island_size)
    rec=dict(s14_sha256=PIN,scope=__doc__,shape=[a.R,a.B,a.C],bits=a.bits,
             seeds='same deterministic groupwise Krylov starting vector, seed 2911+713*group',
             work=dict(geometry_choices_per_group=4,solver='exact rank-capped PSD block',sweeps=a.sweeps),
             hypothesis='using repeated within-island programs allows more economical nonlocal dense rays.',
             islands=[x.tolist() for x in bank.parts],local_atlas_sizes=[len(x) for x in bank.bank],
             max_islands_per_ray=a.max_islands,results=[])
    for arm in a.arms:
        words,u,w,err,trace=fit(t,pair,bank,arm,a.R,a.B,a.C,a.bits,a.sweeps,a.mode_count,2911,a.max_islands)
        arc,metrics=finish(origin,words,u,w,a.bits,bank.edges)
        assert abs(metrics['error_2']-err[-1])<2.e-8
        F=pair.feature(u)
        Q=qr(F.reshape(-1,len(t)).T,mode='economic',check_finite=False)[0]
        projected=Q.T@(t@Q)
        fl=np.sqrt(max(0.,float(np.vdot(t,t)-np.vdot(projected,projected))))
        path=a.out/f'{arm}-R{a.R}-b{a.bits}.npz'
        np.savez_compressed(path,**arc)
        item=dict(arm=arm,R=a.R,artifact_name=path.name,artifact_sha256=sha(path),metrics=metrics,
                  refit=err,trace=trace,wholespan_lower_Ha=float(fl),program_stats=bank.word_stats(words,u))
        rec['results'].append(item)
        (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
        print(arm,'done',metrics, item['wholespan_lower_Ha'],item['program_stats'],flush=True)

if __name__=='__main__':main()

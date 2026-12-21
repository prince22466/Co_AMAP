"""Deterministic exact-lattice polish for FeMoCo's fixed two-body chart.

The proposed one-body edits are ordinary Givens words. Each row move
directly minimizes the physical one-body matrix Frobenius error at held
offset/eigenvalue assignment. End-of-sweep audits reassign as in the
unmodified word kernel. All two-body words, coefficients, and organizer
shifts are frozen.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr
from scipy.optimize import minimize, linear_sum_assignment
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words
from quantized_pursuit import PairBasis

CAP = 3355599588.3155375 / 4.851791184745198


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(words, edges, bits):
    x = reconstruct_u_vectors(words / (1 << (bits - 1)), edges)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def rays(word, edges, bits):
    """For angle j and change d: u(d)=u+(cos(d)-1)P[j]+sin(d)D[j]."""
    n = len(word) + 1
    theta = np.pi * word / (1 << (bits - 1))
    co, sn = np.cos(theta), np.sin(theta)
    after = np.empty((n-1,2))
    state = np.eye(n)[0].copy()
    for i, (p, q) in enumerate(edges):
        a,b = state[p],state[q]
        state[p],state[q] = co[i]*a-sn[i]*b,sn[i]*a+co[i]*b
        after[i] = state[p],state[q]
    proj, der = np.empty((n-1,n)),np.empty((n-1,n))
    suffix = np.eye(n)
    for i in range(n-2,-1,-1):
        p,q=edges[i]
        a,b=after[i]
        sp,sq=suffix[:,p].copy(),suffix[:,q].copy()
        proj[i],der[i] = a*sp+b*sq,-b*sp+a*sq
        suffix[:,p],suffix[:,q] = co[i]*sp+sn[i]*sq,-sn[i]*sp+co[i]*sq
    return state, proj, der


def candidates_one(word, edges, bits, dlist):
    u,P,D = rays(word,edges,bits)
    d = np.pi * dlist / (1 << (bits - 1))
    cand = u+(np.cos(d)[:,None,None]-1)*P+np.sin(d)[:,None,None]*D
    return u,cand


def rayleigh(inputs, objective):
    return np.einsum("...i,...i->...",inputs@objective,inputs)


def row_polish(word, objective, edges, bits, single_d, moves, pairs):
    x=word.copy(); count=[0,0]
    for _ in range(moves):
        baseline,cand=candidates_one(x,edges,bits,single_d)
        old=float(baseline@objective@baseline)
        q=rayleigh(cand,objective)
        ii,jj=np.unravel_index(q.argmax(),q.shape)
        if q[ii,jj]>old+1.e-13:
            x[jj]=(x[jj]+single_d[ii])%(1<<bits)
            count[0]+=1
            continue
        if not pairs:
            break
        # Search pairs even if no single change helps. Use both digits at
        # each of 12 least costly coordinates, including unfavorable moves.
        best_indices=np.argsort(np.max(q,axis=0))[-12:]
        j,k=np.triu_indices(len(best_indices),k=1)
        j,k=best_indices[j],best_indices[k]
        dd=np.array([(-1,-1),(-1,1),(1,-1),(1,1)])
        choices=np.broadcast_to(x,(len(j),len(dd),len(x))).copy()
        choices[np.arange(len(j))[:,None],np.arange(len(dd)),j[:,None]]+=dd[:,0]
        choices[np.arange(len(j))[:,None],np.arange(len(dd)),k[:,None]]+=dd[:,1]
        choices%=1<<bits
        choices=choices.reshape(-1,len(x))
        alternatives=decode(choices,edges,bits)
        val=rayleigh(alternatives,objective)
        idx=val.argmax()
        if val[idx]>old+1.e-13:
            x=choices[idx].copy();count[1]+=1;continue
        break
    return x,count


class Physical:
    def __init__(self, path):
        d=dict(np.load(path,allow_pickle=False));p=load_inputs(path)
        self.d,self.p=d,p
        n=self.n=p.num_orbitals
        F=self.pair=PairBasis(n)
        self.edges=d["tree_edges"];self.bits=int(d["bits"])
        self.seed_words=d["angle_words"]; self.seed_a=p.W.ravel()
        u=decode(self.seed_words,self.edges,self.bits)
        self.x=(p.w.transpose(0,2,1)@F.feature(u[n:].reshape(*p.w.shape[:2],n))).reshape(-1,len(F.i))
        ref=p.ref
        base=ref["oei"]-0.5*np.einsum("prrq->pq",ref["tei"])-.5*ref["electrons"]*p.S+p.beta_1*np.eye(n)
        self.base=base[F.i,F.j]*F.d
        self.energy_const=p.energy_upper-ref["ecore"]+ref["electrons"]*p.beta_1
        self.absw=np.abs(p.w).sum(axis=1).ravel()
        self.sumw=p.w.sum(axis=1).ravel()

    def word_shift(self, a, words):
        assert np.array_equal(words[self.n:],self.seed_words[self.n:])
        d=self.d|dict(H2_I=(a+self.sumw).reshape(self.p.W.shape),
                      angle_words=words,actual=words)
        return d

    def audit(self, a, words):
        d=self.word_shift(a,words)
        return evaluate_words(load_inputs(d),words,self.edges,self.bits)

    def spectrum(self, a, U):
        hv=self.base-a@self.x
        mat=self.pair.unpack(hv)
        ev,v=eigh(mat,check_finite=False)
        rr,cc=linear_sum_assignment(-np.abs(U@v))
        values=np.empty_like(ev);values[rr]=ev[cc]
        return mat,ev,v,rr,cc,values

    def stats(self, a, w, grad=False):
        U=decode(w[:self.n],self.edges,self.bits)
        h,e,v,ii,jj,values=self.spectrum(a,U)
        f=self.pair.feature(U)
        hv=h[self.pair.i,self.pair.j]*self.pair.d
        e1=hv-values@f
        s=float(e1@e1)
        G=float(self.energy_const+(np.abs(e)-e).sum()+.5*(a@a))
        L=float(np.abs(e).sum()+.25*np.sum((self.absw+np.abs(a+self.sumw))**2))
        lam=np.sqrt(G*(2*L-G)) if 0<G<2*L else 1.e6
        if not grad:
            return dict(E1_Ha=np.sqrt(s),lambda_eff=float(lam),gap_Ha=G,Lambda=L)
        eigf=self.pair.feature(v.T)
        ge=-2*self.x@(e1-(f[ii]@e1)@eigf[jj])
        gG=a+2*self.x@eigf[e<0].sum(axis=0)
        gL=-self.x@(np.sign(e)@eigf)+.5*(self.absw+np.abs(a+self.sumw))*np.sign(a+self.sumw)
        gn=((L-G)*gG+G*gL)/lam
        return s,ge,float(lam),gn

    def fixed_regression_bound(self,w):
        # If both the entire eigenvalue vector and all offsets were free
        # (dropping physical spectral matching and resource constraints),
        # the best possible E1 at these fixed one-body words is this
        # projection residual. Take extra columns even if rank deficient.
        z=decode(w[:self.n],self.edges,self.bits)
        q,_=qr(np.concatenate((self.x,self.pair.feature(z))).T,mode="economic")
        return float(np.linalg.norm(self.base-q@(q.T@self.base)))

    def sweep(self, a, w, count, pairs):
        U=decode(w[:self.n],self.edges,self.bits)
        h,e,v,ii,jj,vals=self.spectrum(a,U)
        label=vals.copy()
        residual=h-np.einsum("i,ij,ik->jk",vals,U,U)
        proposal=w.copy();tr=np.zeros(2,dtype=int)
        # Work on dominant one-body channels first; rotate scan direction
        # with sweeps to avoid prescribing its optimum.
        order=np.argsort(-np.abs(vals),kind="stable")
        if count%2:
            order=order[::-1]
        for j in order:
            mu=vals[j]
            if abs(mu)<1.e-11:
                continue
            t=mu*np.outer(U[j],U[j])
            objective=np.sign(mu)*(residual+t)
            pn,moved=row_polish(proposal[j],objective,self.edges,self.bits,
                                np.array([-2,-1,1,2]),6,pairs)
            if np.any(moved):
                vec=decode(pn[None],self.edges,self.bits)[0]
                residual+=t-mu*np.outer(vec,vec)
                U[j]=vec
                proposal[j]=pn
                tr+=moved
        _,_,_,_,_,new=self.spectrum(a,U)
        if not np.allclose(new,label,rtol=0.,atol=2.e-10):
            # Reject any single relabeling if it no longer improves the
            # actual unchanged assignment-based objective.
            if self.stats(a,proposal)["E1_Ha"]>=self.stats(a,w)["E1_Ha"]-1.e-12:
                return w.copy(),dict(single_moves=0,pair_moves=0,reassigned=False,discarded_unmatched=True)
        assert self.stats(a,proposal)["E1_Ha"]<=self.stats(a,w)["E1_Ha"]+1.e-12
        return proposal,dict(single_moves=int(tr[0]),pair_moves=int(tr[1]),
                             reassigned=bool(np.any(new!=label)))

    def offset_fit(self, a, w, cap, nit):
        # Short staged L-BFGS restart with exact merit/admission.
        ip=a.copy()
        best=a.copy(); m=self.stats(a,w); result=[]
        for weight in (.003,.1):
            def obj(cur):
                e,ge,lam,gl=self.stats(cur,w,True)
                g=max(0.,lam-(cap-.08))
                reg=cur-ip
                return float(e+weight*g*g+1.e-5*(reg@reg)),ge+2*weight*g*gl+2.e-5*reg
            ret=minimize(obj,best,method="L-BFGS-B",jac=True,
                        options=dict(maxiter=nit,ftol=1.e-12,gtol=1.e-9))
            for al in (1.,.75,.5,.25):
                p=best+al*(ret.x-best)
                st=self.stats(p,w)
                if (st["E1_Ha"]<m["E1_Ha"]-1.e-10 and st["lambda_eff"]<=cap
                    and st["gap_Ha"]>3.914898 and st["Lambda"]>49.):
                    best,m=p,st
                    break
            result.append(dict(weight=weight,used_iterations=int(ret.nit),accepted=m))
        return best,result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--rounds",type=int,default=5)
    p.add_argument("--arms",nargs="+",default=["lattice_only","offset_only","alternating"],
                   choices=("lattice_only","offset_only","alternating"))
    p.add_argument("--iterations",type=int,default=32)
    p.add_argument("--stop-at-E1",type=float,help="Optional early stop at the first admitted E1 checkpoint.")
    p.add_argument("--keep-checkpoints",action="store_true",help="Save intermediate physical NPZ files for later exact repricing.")
    p.add_argument("--max-cost-product",type=int,default=9654963,
                   help="Screening T×Q estimate; final audit recompiles the actual new word table.")
    x=p.parse_args()
    x.out.mkdir(parents=True,exist_ok=True)
    if x.rounds<=0 or x.iterations<=0:
        p.error("positive rounds and iterations required")
    ph=Physical(x.archive)
    start=ph.audit(ph.seed_a,ph.seed_words)
    cap=CAP/x.max_cost_product
    shape=list(ph.p.w.shape)
    out=dict(seed_sha256=hash_file(x.archive),shape=shape,bits=ph.bits,
             initial_word_metrics=start,cap=cap,budget=CAP,controls={})
    print("seed",start,flush=True)
    for arm in x.arms:
        a,w=ph.seed_a.copy(),ph.seed_words.copy()
        trace=[]
        for j in range(x.rounds):
            d={}
            if arm!="offset_only":
                w,d["lattice"]=ph.sweep(a,w,j,True)
            if arm!="lattice_only":
                a,d["offset"]=ph.offset_fit(a,w,cap,x.iterations)
            rec=dict(step=j+1,**ph.stats(a,w),**d)
            trace.append(rec);print(arm,rec,flush=True)
            if x.keep_checkpoints:
                np.savez_compressed(x.out/f"{arm}-{j+1:02d}.npz",**ph.word_shift(a,w))
            if (x.stop_at_E1 is not None and rec["E1_Ha"]<=x.stop_at_E1
                and rec["lambda_eff"]<=cap and rec["gap_Ha"]>3.914898 and rec["Lambda"]>49.):
                break
        metrics=ph.audit(a,w)
        assert abs(metrics["error_1"]-trace[-1]["E1_Ha"])<1.e-9
        assert abs(metrics["lambda_eff"]-trace[-1]["lambda_eff"])<1.e-9
        assert metrics["error_2"]==start["error_2"]
        floor=ph.fixed_regression_bound(w)
        assert floor<=metrics["error_1"]+1.e-9
        cand=x.out/f"{arm}.npz"
        np.savez_compressed(cand,**ph.word_shift(a,w))
        out["controls"][arm]=dict(metrics=metrics,trace=trace,
                                  arbitrary_fixed_words_relaxed_floor_Ha=floor,
                                  changed_one_body_words=int(np.sum(w[:ph.n]!=ph.seed_words[:ph.n])),
                                  sha256=hash_file(cand))
        print(arm,"final",out["controls"][arm]["metrics"],"floor",floor,flush=True)
    (x.out/"receipt.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()

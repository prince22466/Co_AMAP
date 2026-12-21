"""Fixed FeMoCo b10 angle neighborhood with an exact molecular-gap trust gate.

The test holds every physical coefficient constant. Every proposal checks
the true updated two-body Frobenius residual and recomputes all spectral
quantities of the actual one-body Hamiltonian. This is not a QROM-only
estimate and does not change any limit, reference, or scoring code.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import numpy as np

from alternate_quant import report
from angle_gauge import gauge_words
from angle_screen import Problem, encode
from compact_refine import State, angle_pullback
from dfthcsos.scoreinfra.dfthc_math import lambda_h2
from dfthcsos.verify import evaluate_words, passes_accuracy


def spectral_metrics(h1, l2, ebase):
    vals, vecs=np.linalg.eigh(h1)
    raw=float(np.sum(np.abs(vals))+l2)
    gap=float(ebase+np.sum(np.abs(vals))-np.sum(vals))
    eff=float(np.sqrt(gap*(2*raw-gap))) if 0<gap<2*raw else float("inf")
    return raw,gap,eff,vals,vecs


def effective_operator(raw,gap,eff,vals,vecs):
    # E_gap = E_upper - E_SOS. Its derivative is sign(H1)-I, not
    # I-sign(H1). Gradient holds the physical coefficient matrix fixed.
    sgn=(vecs*np.sign(vals))@vecs.T
    return ((raw-gap)*(sgn-np.eye(len(vals)))+gap*sgn)/eff


class GapTracker:
    def __init__(self, p, edges, words, bits):
        self.p=p
        self.st=State(p,edges,words.copy(),bits)
        self.bits=bits
        p_in=p.inputs
        self.native=np.einsum("rc,rbc->rb",p_in.W,p.w).ravel()
        self.l2=lambda_h2(p.w,p_in.W)
        self.ebase=(float(p_in.energy_upper)-float(p_in.ref["ecore"])
                    +float(p_in.ref["electrons"])*p_in.beta_1
                    +.5*float(np.sum(p_in.W**2)))
        self.hbase=p.h1-.5*p_in.ref["electrons"]*p_in.S+p_in.beta_1*np.eye(p.n)
        self.h=self.from_scratch()
        self.stats=spectral_metrics(self.h,self.l2,self.ebase)

    def from_scratch(self):
        pack=np.einsum("rc,rck->k",self.p.inputs.W,self.st.x,optimize=True)
        return self.hbase-self.p.unpack(pack[None])[0]

    def grad(self):
        e2grad,curv=self.st.grad()
        w=self.st.words
        eff_op=effective_operator(*self.stats)
        d_u=-2*self.native[:,None]*(self.st.u@eff_op)
        _,(wgrad,)=angle_pullback(self.st.edges,w,self.bits,self.st.u,d_u)
        return e2grad,curv,wgrad

    def trial(self, rows, cols, signs):
        delta, trail=self.st.trial(rows,cols,signs)
        feature_delta=trail[-2]
        pack=self.native[rows]@feature_delta
        next_h=self.h-self.p.unpack(pack[None])[0]
        next_stats=spectral_metrics(next_h,self.l2,self.ebase)
        return delta,trail,next_h,next_stats

    def apply(self, t):
        delta,trail,self.h,self.stats=t
        self.st.apply(trail,delta)

    def exact_report(self):
        p=self.p
        exact=p.packed_error(p.packed_x(p.vectors(self.st.words,self.st.edges,self.bits)))
        h_drift=float(np.max(np.abs(self.h-self.from_scratch())))
        r_drift=float(np.max(np.abs(self.st.r-exact)))
        e2_approx=float(np.sqrt(self.st.cost2))
        if h_drift>1e-8 or r_drift>1e-8 or abs(e2_approx-float(np.linalg.norm(exact)))>8e-8:
            raise ArithmeticError(f"Incremental chemistry drift H={h_drift}, residual={r_drift}")
        one=encode(self.stats[-1].T,self.st.edges,self.bits,short=True)
        table,err=gauge_words(np.concatenate((one,self.st.words)),self.st.edges,self.bits)
        m=evaluate_words(p.inputs,table,self.st.edges,self.bits)
        if abs(m["error_2"]-e2_approx)>8e-8 or abs(m["lambda_eff"]-self.stats[2])>8e-7:
            raise ArithmeticError(f"Official metrics disagree: {m}, exact stats={self.stats[:3]}")
        return m,table,err,h_drift,r_drift


def optimize(tracker, steps, alpha, cap=.01998, min_gap=3.9152):
    st=tracker.st
    step=np.pi/(1<<(tracker.bits-1))
    refs=(0., alpha, 4*alpha)
    for it in range(steps):
        e2grad,curv,wgrad=tracker.grad()
        oldeff=tracker.stats[2]
        oldcost=st.cost2
        feasible=oldcost<=cap**2
        chosen=None
        for weight in (refs[::-1] if feasible else refs[:1]):
            grad=e2grad+weight*wgrad
            for scale in (1.,.50):
                gain=np.abs(grad)*step-scale*curv*step**2
                cols=np.argmax(gain,axis=1)
                g=gain[np.arange(len(cols)),cols]
                order=np.argsort(-g,kind="stable")
                support=int(np.count_nonzero(g>0))
                prior=-1
                for size in (192,96,48,24,12,6,3,1):
                    n=min(size,support)
                    if n<=0: break
                    if n==prior: continue
                    prior=n
                    rows=order[:n]
                    cs=cols[rows]
                    signs=np.where(grad[rows,cs]<0,1,-1)
                    t=tracker.trial(rows,cs,signs)
                    delta,_,_,(raw,gap,eff,_,_)=t
                    if not (raw>49.0 and gap>min_gap and np.isfinite(eff)): continue
                    if feasible:
                        accept=oldcost+delta<=cap**2 and eff<=oldeff-1e-9
                        # Gentle feasibility-only move if no improving gap
                        # move can be found; keep the best exact gate result.
                        if weight==0:
                            accept=oldcost+delta<=cap**2 and delta<-1e-14 and eff<=oldeff+0.000002
                    else:
                        accept=delta<-1e-14
                    if accept:
                        tracker.apply(t)
                        chosen=(n,weight,scale)
                        break
                if chosen is not None: break
            if chosen is not None: break
        if chosen is None:
            report(phase="stalled",iteration=it+1,e2=float(np.sqrt(st.cost2)),lambda_eff=oldeff)
            return
        if it%10==0 or it+1==steps:
            report(phase="trust",iteration=it+1,rows=chosen[0],alpha=chosen[1],
                   curvature=chosen[2],e2=float(np.sqrt(st.cost2)),lambda_eff=tracker.stats[2],
                   E_gap=tracker.stats[1])


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("source",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("--bits",type=int,default=10)
    a.add_argument("--steps",type=int,default=84)
    a.add_argument("--alpha",type=float,default=4e-6)
    a.add_argument("--cap",type=float,default=.01998)
    q=a.parse_args()
    p=Problem(q.source)
    e=p.data["tree_edges"]
    w=p.data["angle_words"]
    source_sha=hashlib.sha256(q.source.read_bytes()).hexdigest()
    m0=evaluate_words(p.inputs,w,e,q.bits)
    report(phase="source",source_sha256=source_sha,metrics=m0,shape=list(p.w.shape))
    t=GapTracker(p,e,w[p.n:],q.bits)
    before,_,_,_,_=t.exact_report()
    if abs(before["lambda_eff"]-m0["lambda_eff"])>1e-8:
        raise ArithmeticError("Baseline tracker not equivalent to official word metrics")
    optimize(t,q.steps,q.alpha,q.cap)
    m,table,gauge_err,hdr,rdr=t.exact_report()
    passed=bool(passes_accuracy(m))
    report(phase="result",bits=q.bits,shape=list(p.w.shape),passed_word_gates=passed,
           verified_circuit=False,metrics=m,gauge_alignment_error=gauge_err,
           max_h_drift=hdr,max_r_drift=rdr)
    if not passed: return
    U=p.vectors(table[p.n:],e,q.bits).reshape(p.w.shape[:2]+(p.n,))
    data=p.data|dict(U=U,angle_words=table)
    with q.output.open("xb") as h:
        np.savez_compressed(h,**data)
    report(phase="export",candidate=q.output.name,
           candidate_sha256=hashlib.sha256(q.output.read_bytes()).hexdigest())


if __name__=="__main__":
    main()

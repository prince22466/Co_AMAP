"""Fit FeMoCo coefficient Gram blocks for fixed quantized orbital projectors.

The full-rank experiment is convex in the per-rho positive semidefinite Gram
of coefficients. Allow all rank-B Gram blocks, ignoring one-body and gap
gates during this diagnostic, so a failed two-body dual bound is meaningful
beyond a particular refit or rank-C budget. No circuits or verifier changes.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from angle_screen import Problem, encode, huffman


def inner(a,b):
    return float(np.einsum("...i,...i->",a.ravel(),b.ravel()))


def project_psd(Y):
    lam,v=np.linalg.eigh((Y+Y.swapaxes(-1,-2))*.5)
    return (v*np.maximum(lam,0)[...,None,:])@v.swapaxes(-1,-2)


class BlockFit:
    def __init__(self, p, words, edges, bits):
        self.p=p
        u=p.vectors(words,edges,bits)
        X=(p.scale*u[:,p.a]*u[:,p.b]).reshape(p.w.shape[:2]+(-1,))
        q, r0=np.linalg.qr(X.transpose(0,2,1),mode='reduced')
        self.rows,self.width,self.dim=q.shape[0],q.shape[2],q.shape[1]
        if np.max(np.abs(q.transpose(0,2,1)@q-np.eye(self.width)))>1e-8:
            raise ValueError("Nonorthogonal block")
        q_all=np.ascontiguousarray(q.transpose(1,0,2)).reshape(self.dim,-1)
        self.Q=q_all
        gamma=(q_all.T@q_all).reshape(self.rows,self.width,self.rows,self.width)
        self.G=np.ascontiguousarray(gamma.transpose(2,0,1,3))
        self.gram_diag=np.stack([self.G[r,r] for r in range(self.rows)])
        U=q_all.T@p.target
        self.D=(U.reshape(self.rows,self.width,self.dim)@q)
        z=r0@p.w
        self.r0=r0
        self.Y=z@z.transpose(0,2,1)
        self.S=self.D-self.projected(self.Y)
        self.trace=float(np.trace(p.target))
        self.norm2=inner(p.target,p.target)-inner(self.Y,self.D+self.S)
        if self.norm2<=0:
            raise ValueError("Invalid initial molecular residual")
    def projected(self,Y):
        full=np.zeros_like(Y)
        for i in range(len(Y)):
            a=self.G[i]
            full+=(a@Y[i])@a.transpose(0,2,1)
        return full
    def tile(self,j):
        new=project_psd(self.Y[j]+self.S[j])
        update=new-self.Y[j]
        change=inner(update,update)-2*inner(self.S[j],update)
        if change>1e-11:
            raise ArithmeticError(f"PSD update increased residual {change}")
        self.Y[j]=new
        g=self.G[j]
        self.S-=(g@update)@g.transpose(0,2,1)
        self.norm2+=change
    def sym(self):
        self.S=(self.S+self.S.transpose(0,2,1))*.5
    def receipt(self,sweep):
        norm2=max(0,self.norm2)
        rm=norm2+inner(self.S,self.Y)
        tr=self.trace-float(np.trace(self.Y,axis1=-2,axis2=-1).sum())
        # Certificate 1: subtract a small common shift until all block
        # projections of the residual are negative semidefinite.
        delta=max(float(np.linalg.eigvalsh(self.S).max()),0.)+1e-10
        dsq=norm2-2*delta*tr+self.dim*delta**2
        lower1=(rm-delta*self.trace)/np.sqrt(dsq)
        # Certificate 2: subtract a sum of embedded positive parts. Each
        # block's own part cancels its positive residual; neighboring parts
        # can only help because they are all PSD.
        E=project_psd(self.S)
        Ep=self.projected(E)
        sqE=inner(E,Ep)
        rem=self.S-Ep
        d2=max(float(np.linalg.eigvalsh(rem).max()),0.)+1e-10
        trace_E=float(np.trace(E,axis1=-2,axis2=-1).sum())
        nsq=norm2-2*inner(self.S,E)+sqE-2*d2*(tr-trace_E)+self.dim*d2**2
        lower2=(rm-inner(self.D,E)-d2*self.trace)/np.sqrt(nsq)
        g1=float(np.linalg.eigvalsh(self.S-delta*self.gram_diag).max())
        g2=float(np.linalg.eigvalsh(rem-d2*self.gram_diag).max())
        if max(g1,g2)>1e-11:
            raise ArithmeticError("Dual not numerically negative on every block")
        return {"sweep":sweep,"primal_error2":float(np.sqrt(norm2)),
                "dual_lower_error2":max(0.,float(lower1),float(lower2)),
                "shift_lower_bound":float(lower1),"sum_psd_lower_bound":float(lower2),
                "shift_dual_max_projected_eigenvalue":g1,"psd_dual_max_projected_eigenvalue":g2}
    def reconstruct(self, blocks):
        pred=np.zeros_like(self.p.target)
        for r in range(self.rows):
            q=self.Q[:,r*self.width:(r+1)*self.width]
            pred+=(q@blocks[r])@q.T
        return pred
    def reconcile(self):
        res=self.p.target-self.reconstruct(self.Y)
        measured=inner(res,res)
        err=float(np.sqrt(measured)); drift=abs(measured-self.norm2)
        if drift>1e-8:
            raise ArithmeticError(f"Direct packed residual did not reconcile: {drift}")
        dual=res-self.reconstruct(project_psd(self.S))
        # Confirm both feasibility and objective directly in original packed
        # coordinates, separate from the incremental block contractions.
        q=self.Q.T.reshape(self.rows,self.width,self.dim)
        DUq=(self.Q.T@dual).reshape(self.rows,self.width,self.dim)
        maxeig=float(np.linalg.eigvalsh(DUq@q.transpose(0,2,1)).max())
        diag=max(maxeig,0.)+1e-8
        k=np.arange(self.dim)
        dual[k,k]-=diag
        projections=(self.Q.T@dual).reshape(self.rows,self.width,self.dim)@q.transpose(0,2,1)
        maxeig_final=float(np.linalg.eigvalsh(projections).max())
        if maxeig_final >= -1e-9:
            raise ArithmeticError("Direct dual validation failed")
        lower=inner(self.p.target,dual)/np.linalg.norm(dual)
        return {"direct_primal_error2":err,"max_drift_error2_squared":drift,
                "direct_dual_lower_error2":float(lower),
                "direct_dual_max_projected_eigenvalue":maxeig_final,
                "direct_dual_extra_identity_shift":diag}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("input",type=Path)
    a.add_argument("--bits",type=int,required=True)
    a.add_argument("--tree",choices=("s14","huff_weighted"),default="huff_weighted")
    a.add_argument("--sweeps",type=int,default=80)
    a.add_argument("--report-every",type=int,default=5)
    a.add_argument("--no-stop",action="store_true",help="Continue after dual proves failure.")
    a.add_argument("--save-state",type=Path)
    a.add_argument("--init-state",type=Path)
    args=a.parse_args()
    p=Problem(args.input)
    edges = p.data["tree_edges"] if args.tree=="s14" else huffman(p.u,np.sum(p.w**2,axis=2).ravel())
    words=encode(p.u,edges,args.bits,short=True)
    f=BlockFit(p,words,edges,args.bits)
    if args.init_state:
        with np.load(args.init_state,allow_pickle=False) as warm:
            for n,expected in (("angle_words",words),("tree_edges",edges),("brot",args.bits),("r0",f.r0)):
                np.testing.assert_array_equal(warm[n],expected)
            f.Y=warm["Y"].copy()
        f.S=f.D-f.projected(f.Y)
        f.norm2=inner(p.target,p.target)-inner(f.Y,f.D+f.S)
    print(json.dumps({"bits":args.bits,"tree":args.tree,"shape":p.w.shape,"free_psd_rank":f.width}),flush=True)
    for it in range(args.sweeps+1):
        checked=False
        if it%args.report_every==0 or it==args.sweeps:
            f.sym()
            result=f.receipt(it)
            print(json.dumps(result),flush=True)
            checked=True
        if it==args.sweeps or (checked and not args.no_stop and result["dual_lower_error2"]>.020001):
            break
        for r in range(f.rows):
            f.tile(r if it%2==0 else f.rows-1-r)
    print(json.dumps(f.reconcile()),flush=True)
    if args.save_state:
        with args.save_state.open("xb") as file:
            np.savez_compressed(file,Y=f.Y,r0=f.r0,angle_words=words,tree_edges=edges,brot=args.bits)


if __name__=="__main__":
    main()

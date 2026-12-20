"""Low-rank trust moves for fixed-width FeMoCo angle words.

Compute exact differences to the fixed molecular Gram residual. The search
starts from physical Givens words and accepts only actual residual reductions.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from angle_screen import Problem, encode, huffman


def angle_pullback(edges, words, bits, u, *adjoints):
    """Contract row gradients with derivatives of the ordered Givens rotations."""
    theta=(np.pi/(2**(bits-1))) * words
    u=u.copy()
    adjoints=[g.copy() for g in adjoints]
    sin,cos=np.sin(theta),np.cos(theta)
    mass=np.empty_like(theta)
    av=[np.empty_like(theta) for _ in adjoints]
    for i,(p,c) in reversed(list(enumerate(edges))):
        x,y = u[:,p].copy(),u[:,c].copy()
        si,ci=sin[:,i],cos[:,i]
        mass[:,i]=x*x+y*y
        for g, out in zip(adjoints,av):
            gx,gy = g[:,p].copy(),g[:,c].copy()
            out[:,i]=-y*gx+x*gy
            g[:,p], g[:,c]=ci*gx+si*gy,ci*gy-si*gx
        u[:,p],u[:,c]=ci*x+si*y,ci*y-si*x
    return mass,av


class State:
    def __init__(self,p,edges,words,bits):
        self.p,self.edges,self.words,self.bits=p,edges,words,bits
        self.u=p.vectors(words,edges,bits)
        self.x=p.packed_x(self.u)
        self.r=p.packed_error(self.x)
        self.rho,self.b,self.c=p.w.shape
        self.vec=p.n-1
        self.k=p.target.shape[0]
        self.w=p.w
        self.a=(self.w@self.x).reshape(-1,self.k)
        self.ar=self.a@self.r
        self.cost2=float(np.linalg.norm(self.r)**2)
    def feature(self,u):
        p=self.p
        return p.scale*u[:,p.a]*u[:,p.b]
    def grad(self):
        p=self.p
        A=p.unpack(self.a)
        aa=2*np.einsum("ijk,ik->ij",A,self.u,optimize=True)
        del A
        AR=p.unpack(self.ar)
        ag=8*np.einsum("ijk,ik->ij",AR,self.u,optimize=True)
        del AR
        mass,(proj,grad)=angle_pullback(self.edges,self.words,self.bits,self.u,aa,ag)
        gauss=2*(2*mass*(self.a*self.a).sum(axis=1,keepdims=True)+proj**2)
        return grad,gauss
    def trial(self, rows, cols, signs):
        # The caller selects at most one angle per molecular vector.
        assert len(rows)==len(set(rows.tolist()))
        ww=self.words[rows].copy()
        ww[np.arange(len(rows)),cols]=(ww[np.arange(len(rows)),cols]+signs)%(2**self.bits)
        uu=self.p.vectors(ww,self.edges,self.bits)
        b=self.feature(uu)-self.feature(self.u[rows])
        a=self.a[rows]
        owner=rows//self.b
        grp=[]
        gb=np.zeros_like(b)
        for r in np.unique(owner):
            ids=np.flatnonzero(owner==r)
            p=self.w[r,rows[ids]%self.b]
            G=p@p.T
            gb[ids]=G@b[ids]
            grp.append((r,ids,p))
        # delta M = L.T @ DL, with L=(A,B), DL=(B,A+G@B).
        L=np.concatenate((a,b),axis=0)
        DL=np.concatenate((b,a+gb),axis=0)
        br=b@self.r
        inner=2*np.einsum("ij,ij->",self.ar[rows],b)+np.einsum("ij,ij->",br,gb)
        cross=L@DL.T
        norm2=float(np.einsum("ij,ji->",cross,cross))
        delta=2*inner+norm2
        return float(delta),(rows,ww,uu,grp,L,DL,b,br)
    def apply(self,new,delta):
        rows,ww,uu,grp,L,DL,b,br=new
        self.words[rows]=ww
        self.u[rows]=uu
        for r,ind,p in grp:
            xr=self.w[r]
            self.x[r] += p.T@b[ind]
            s=slice(r*self.b,(r+1)*self.b)
            G=xr@p.T
            self.a[s] += G@b[ind]
            self.ar[s] += G@br[ind]
        self.ar += (self.a@L.T)@DL
        self.r += L.T@DL
        self.cost2+=delta


def run(p,edges,words,bits,cycles):
    step=np.pi/(2**(bits-1))
    state=State(p,edges,words,bits)
    print(json.dumps({"cycle":0,"error_2":np.sqrt(state.cost2)}),flush=True)
    for it in range(cycles):
        grad,curv=state.grad()
        increase=np.where(grad<0,+1,-1)
        gain=(abs(grad)*step-curv*step*step)
        # One move per molecule at a time; each exact acceptance handles
        # correlations between different molecules in the same DFTHC group.
        cols=gain.argmax(axis=1)
        rows=np.argsort(-gain[np.arange(len(cols)),cols],kind="stable")
        positive=int(np.sum(gain[np.arange(len(cols)),cols]>0))
        does=False
        for batch in (128,64,32,16,8,4,2,1):
            n=min(batch,positive)
            if n==0:
                break
            rr=rows[:n]; cc=cols[rr]
            delta,attempt=state.trial(rr,cc,increase[rr,cc])
            if delta < -1e-14:
                state.apply(attempt,delta)
                does=True
                print(json.dumps({"cycle":it+1,"error_2":np.sqrt(state.cost2),"updates":n,
                                  "positive":positive}),flush=True)
                break
        if not does:
            print(json.dumps({"cycle":it+1,"error_2":np.sqrt(state.cost2),"updates":0,
                              "positive":positive}),flush=True)
            break
        if state.cost2 < .0195**2:
            break
    fresh=p.packed_error(p.packed_x(p.vectors(state.words,edges,bits)))
    discrepancy=float(np.max(np.abs(fresh-state.r)))
    if discrepancy>1e-10 or abs(float(np.linalg.norm(fresh)**2)-state.cost2)>1e-9:
        raise ValueError(f"Incremental residual did not reconcile: {discrepancy}")
    print(json.dumps({"incremental_residual_max_abs_error":discrepancy}),flush=True)
    return state.words


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--bits",type=int,required=True)
    parser.add_argument("--cycles",type=int,default=80)
    parser.add_argument("--tree",choices=("s14","huff_weighted","huff_flat"),default="s14")
    parser.add_argument("--keep-words",action="store_true")
    args=parser.parse_args()
    p=Problem(args.input)
    if args.tree=="s14":
        edges=p.data["tree_edges"]
    else:
        z=np.sum(p.w**2,axis=-1).ravel() if args.tree=="huff_weighted" else np.ones(len(p.u))
        edges=huffman(p.u,z)
    words=p.data["angle_words"][p.n:].copy() if args.keep_words else encode(p.u,edges,args.bits,short=True)
    revised=run(p,edges,words,args.bits,args.cycles)
    m=p.evaluate(revised,edges,args.bits,export=args.output)
    print(json.dumps({"tree":args.tree,"bits":args.bits,"metrics":m}),flush=True)

if __name__=="__main__":
    main()

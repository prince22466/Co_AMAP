"""Molecular FeMoCo Givens-tree/precision screen with optional lattice refinement."""
import argparse
import heapq
import json
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs, evaluate_words
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def to_angles(v, edges, short=False):
    """Reverse a legal top-down Givens tree without changing row projectors."""
    v = np.array(v, dtype=np.float64, copy=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    if short:
        # Keep the root's sign positive by a global projector gauge.
        v *= np.where(v[:,0] < 0, -1.0, 1.0)[:,None]
    words = np.empty((len(v),len(edges)))
    for i,(p,c) in reversed(list(enumerate(edges))):
        x,y = v[:,p].copy(),v[:,c].copy()
        radius = np.hypot(x,y)
        if short:
            radius *= np.where((x < 0) & (p != 0), -1.0, 1.0)
            s = np.where(radius < 0, -1.0, 1.0)
            words[:,i] = np.arctan2(s*y,s*x)
        else:
            words[:,i] = np.arctan2(y,x)
        v[:,p],v[:,c] = radius,0.0
    return words


def huffman(v,w):
    """Lowest modeled weighted angle exposure for fixed orbital importance."""
    weights = (w[:,None]*(v**2)).sum(axis=0)
    heap = [(m,int(i)) for i,m in enumerate(weights)]
    heapq.heapify(heap)
    edges = []
    while len(heap)>1:
        (x,i),(y,j) = heapq.heappop(heap),heapq.heappop(heap)
        p,c = (i,j) if i==0 else (j,i)
        edges.append([p,c])
        heapq.heappush(heap,(x+y,p))
    return np.array(edges[::-1],dtype=np.int64)


def tree_for(order):
    """Generate an exactly balanced binary partition on a supplied orbital ordering."""
    def walk(values):
        if len(values) < 2:
            return []
        left, right = values[::2],values[1::2]
        return [(left[0],right[0]),*walk(left),*walk(right)]
    return np.asarray(walk(list(order)),dtype=np.int64)


def encode(v, edges, bits, short=False):
    return (np.rint(to_angles(v,edges,short=short)*(2**(bits-1)/np.pi)).astype(np.int64)
            % (2**bits))


class Problem:
    def __init__(self, path):
        self.path = path
        with np.load(path,allow_pickle=False) as data:
            self.data = {k:data[k] for k in data.files}
        self.inputs = load_inputs(path)
        case = self.inputs
        self.n = case.num_orbitals
        self.u = self.data["U"].astype(np.float64).reshape(-1,self.n)
        self.u /= np.linalg.norm(self.u,axis=1,keepdims=True)
        self.w = case.w
        self.a,self.b = np.tril_indices(self.n)
        self.scale = np.where(self.a==self.b,1.,np.sqrt(2))
        t = case.ref["tei"][self.a[:,None],self.b[:,None],self.a[None,:],self.b[None,:]].astype(float)
        d = (self.a==self.b).astype(float)
        s = case.S[self.a,self.b]
        t += 0.5*(s[:,None]*d[None,:]+d[:,None]*s[None,:])
        t *= self.scale[:,None]*self.scale[None,:]
        self.target = t
        self.h1 = case.ref["oei"].astype(float)-0.5*np.einsum("prrq->pq",case.ref["tei"].astype(float))
    def vectors(self, words, edges, bits):
        return reconstruct_u_vectors(words/(2**(bits-1)),edges)
    def packed_x(self, u):
        features=(self.scale*u[:,self.a]*u[:,self.b]).reshape(self.w.shape[:2]+(-1,))
        return self.w.transpose(0,2,1)@features
    def spectral_one(self,x):
        case=self.inputs
        pack=np.einsum("rc,rck->k",case.W,x,optimize=True)/self.scale
        W_outer=np.zeros((self.n,self.n))
        W_outer[self.a,self.b]=pack
        W_outer[self.b,self.a]=pack
        h1p=self.h1 - 0.5*case.ref["electrons"]*case.S + case.beta_1*np.eye(self.n)-W_outer
        return np.linalg.eigh(h1p)[1].T
    def packed_error(self,x):
        X=x.reshape(-1,self.target.shape[0])
        return X.T@X-self.target
    def unpack(self,p):
        p=p/self.scale
        a=np.zeros((len(p),self.n,self.n))
        a[:,self.a,self.b]=p
        a[:,self.b,self.a]=p
        return a
    def evaluate(self, two, edges, bits, export=None):
        x=self.packed_x(self.vectors(two,edges,bits))
        one=encode(self.spectral_one(x),edges,bits,short=True)
        words=np.concatenate((one,two),axis=0)
        receipt=evaluate_words(self.inputs,words,edges,bits)
        if export:
            with Path(export).open("xb") as f:
                np.savez_compressed(f,**(self.data|dict(angle_words=words,tree_edges=edges)))
        return receipt


def run(args):
    p=Problem(args.input)
    trees={"s14":p.data["tree_edges"],
           "huff_weighted":huffman(p.u,np.sum(p.w**2,axis=-1).ravel()),
           "huff_flat":huffman(p.u,np.ones(len(p.u))),
           "balanced_consecutive":tree_for(np.arange(p.n))}
    with np.errstate(over='raise',invalid='raise'):
        for name in args.trees:
            e=trees[name]
            exact=p.vectors(encode(p.u,e,30,short=True),e,30)
            assert np.max(np.abs(np.sum(exact*p.u,axis=1))-1.0)<1e-10
            for bits in args.bits:
                two=encode(p.u,e,bits,short=True)
                m=p.evaluate(two,e,bits)
                rec={"tree":name,"bits":bits,"U":"unrounded NPZ U with normalized rows",**m}
                print(json.dumps(rec),flush=True)
                if m["error_1"]<=0.02 and m["error_2"]<=0.02 and m["Lambda"]>49.0 and m["E_gap"]>3.914898 and m["gap_in_domain"] and args.out:
                    p.evaluate(two,e,bits,export=args.out/f"{name}-{bits}.npz")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--trees",nargs="+",default=("s14","huff_weighted","huff_flat","balanced_consecutive"))
    parser.add_argument("--bits",nargs="+",type=int,default=(12,11,10))
    parser.add_argument("--out",type=Path)
    run(parser.parse_args())

if __name__=="__main__":
    main()

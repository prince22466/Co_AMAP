"""Fit an explicit shared, seven-bit, two-table XOR codebook for FeMoCo angles.

The codebook projection optimizes a diagonal surrogate for orbital angle changes.
Actual grouped E2 and a free-covariance E2 lower bound are evaluated separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import qr


def fit_codes(T, w, low, overlap, iters, seed, init, num_codes=128):
    a,d=T.shape
    address=np.arange(a)
    h=address>>low
    s=address% (1<<(low+overlap))
    nh,ns=int(h[-1])+1,int(s.max())+1
    cand=np.arange(num_codes,dtype=np.uint8)[None,None,:]
    gap=np.arange(-127,128)
    cost=(2-2*np.cos(2*np.pi*gap/128)).astype(np.float64)
    def obj():
        pred=H[h]^L[s]
        return float(np.sum(cost[127+pred.astype('int16')-T]*w))
    def update(which,other,idx):
        for i in range(len(which)):
            use=idx[i]
            tried=np.bitwise_xor(cand,other[use,:,None]).astype(np.int16)
            cs=cost[127+tried-T[use,:,None]]
            ev=np.einsum('arc,ar->rc',cs,w[use])
            which[i]=np.argmin(ev,axis=1)
    rng=np.random.default_rng(seed)
    hi=[np.flatnonzero(h==i) for i in range(nh)]
    si=[np.flatnonzero(s==i) for i in range(ns)]
    H=np.zeros((nh,d),dtype=np.uint8)
    if init=="independent":
        L=T[[rng.choice(rows) for rows in si]].copy()
    else:
        L=T[:ns].copy()
        if len(L)!=ns: raise ValueError("initial reference windows incomplete")
    tr=[obj()]
    for _ in range(iters):
        update(H,L[s],hi)
        update(L,H[h],si)
        tr.append(obj())
    if max(np.diff(tr))>1.e-6: raise RuntimeError("nonmonotone exact codeword update")
    return H,L,H[h]^L[s],tr


def compute_target(m):
    n=m.num_orbitals
    p,q=np.tril_indices(n)
    wt=np.where(p==q,1.,np.sqrt(2.))
    t=m.ref["tei"][p[:,None],q[:,None],p[None,:],q[None,:]]*wt[:,None]*wt[None,:]
    eye,S=(p==q).astype(float),m.S[p,q]*wt
    t+=.5*(np.outer(eye,S)+np.outer(S,eye))
    return t,p,q,wt


def screen(T,m,edges,t,p,q,metric):
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    u=reconstruct_u_vectors(T[m.num_orbitals:]/64.,edges)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    F=u[:,p]*u[:,q]*metric
    Q=qr(F.T,mode='economic',check_finite=False)[0]
    floor=np.linalg.norm(t-Q@(Q.T@t@Q)@Q.T)
    r,b,c=m.w.shape
    y=(m.w.transpose(0,2,1)@F.reshape(r,b,-1)).reshape(r*c,-1)
    return dict(unrestricted_fixed_orbitals_E2_floor_ha=float(floor),
                incumbent_weights_grouped_E2_ha=float(np.linalg.norm(t-y.T@y)))


def sensitivity(T,edges,weights):
    # For each ordered rotation on a tree, later rotations are isometries.
    # Its infinitesimal influence norm on this orbital is the pre-rotation
    # amplitude on the parent. Weight generator rows by their coefficient norm.
    n=len(edges)+1
    scale=np.ones(len(T))
    scale[n:]=np.sum(weights*weights,axis=2).ravel()
    scale[:n]=np.mean(scale[n:])
    z=np.zeros((len(T),n)); z[:,0]=1.
    v=np.empty(T.shape)
    for i,(p,c) in enumerate(edges):
        parent=z[:,p].copy()
        v[:,i]=parent*parent
        theta=T[:,i]*(np.pi/64)
        z[:,c]=parent*np.sin(theta)
        z[:,p]=parent*np.cos(theta)
    return v*scale[:,None]+1.e-12


def compile_tables(H,L,low,overlap,A):
    import kickmix as km
    from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
    from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER,word_register
    n=(A-1).bit_length()
    dl,dh=batch_deltas(L,5),batch_deltas(H,5)
    circuits=[]
    for p,q in zip(dh,dl):
        b=km.CircuitBuilder()
        a=list(b.create_quantum_register(n,SELECTION_REGISTER))
        words=[b.create_quantum_register(7,word_register(j)) for j in range(5)]
        anc=list(b.alloc_qubits(max(n-low,low+overlap)-1))
        def emit(tab,bits):
            bits=list(reversed(bits))
            size=1<<len(bits)
            if len(tab)<size:
                tab=np.vstack((tab,np.tile(tab[-1:],(size-len(tab),1))))
            def output(row,ctrl):
                for j,word in enumerate(row):
                    for k in range(7):
                        if (int(word)>>k)&1:
                            if ctrl is None: b.x(words[j][k])
                            else: b.cx(ctrl,words[j][k])
            def walk(block,i,ctrl):
                if np.all(block==block[0]):
                    output(block[0],ctrl); return
                left,right=np.split(block,2)
                if np.array_equal(left,right):
                    walk(left,i+1,ctrl);return
                sel=bits[i]
                if ctrl is None:
                    b.x(sel);walk(left,i+1,sel);b.x(sel);walk(right,i+1,sel)
                else:
                    aux=anc[i-1]
                    b.x(sel);b.init_and(ctrl,sel,aux);b.x(sel)
                    walk(left,i+1,aux);b.cx(ctrl,aux)
                    walk(right,i+1,aux);b.del_and(ctrl,sel,aux)
            walk(tab,0,None)
        emit(p,a[low:])
        emit(q,a[:low+overlap])
        circuit=b.finish_circuit()
        if circuit.num_qubits>128: raise ValueError("width overflow")
        circuits.append(circuit)
    return circuits


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--verifier',required=True,type=Path)
    a.add_argument('--candidate',type=Path,required=True)
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--local-circuits',type=Path)
    a.add_argument('--iterations',type=int,default=10)
    a.add_argument('--low',type=int,default=5)
    a.add_argument('--overlap',type=int,default=2)
    a.add_argument('--seed',type=int,default=66981)
    a.add_argument('--canonical',action='store_true',help='Use inverse-tree chart of identical starting orbitals before fitting')
    a.add_argument('--init',choices=('independent','coherent'),default='independent')
    opt=a.parse_args()
    sys.path.insert(0,str(opt.verifier.resolve().parent))
    from dfthcsos.verify import load_inputs
    path=opt.candidate/'submission.npz'
    m=load_inputs(path)
    with np.load(path,allow_pickle=False) as archive:
        T=archive['angle_words'].astype(np.uint8)
        edges=archive['tree_edges']
    if m.w.shape!=(9,127,45) or T.shape!=(1219,75) or np.any(T>127): raise ValueError("Expected FeMoCo S21")
    t,p,q,metric=compute_target(m)
    
    canonical_error=None
    if opt.canonical:
        from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
        sys.path.insert(0,str((opt.candidate/'research/round06').resolve()))
        from span_postcheck import angles_on_tree
        z=reconstruct_u_vectors(T/64.,edges)
        inv=np.rint(angles_on_tree(z,edges)*64).astype(int)%128
        canonical_error=float(np.max(np.abs(reconstruct_u_vectors(inv/64.,edges)-z)))
        if canonical_error>1e-10:raise RuntimeError('inverse-tree chart is not round-trip exact')
        T=inv.astype(np.uint8)
    W=sensitivity(T,edges,m.w)
    H,L,pred,tr=fit_codes(T,W,opt.low,opt.overlap,opt.iterations,opt.seed,opt.init)
    circuits=compile_tables(H,L,opt.low,opt.overlap,len(T))
    counts=[int(c.operation_statistics().num_toffoli_like) for c in circuits]
    widths=[int(c.num_qubits) for c in circuits]
    result=dict(shape=list(m.w.shape),batch=5,bits=7,
        codebook='raw angle = H[address >> low] XOR L[address % 2**(low+overlap)]; seven-bit entries',
        low=opt.low,overlap=opt.overlap,seed=opt.seed,iterations=opt.iterations,initialization=opt.init,
        num_high_rows=len(H),num_shared_rows=len(L),
        target='tree-sensitivity and coefficient weighted chordal angle deviation; not full-E2 training',
        training_surrogate=tr,unchanged_raw_words=int(np.sum(T==pred)),num_raw_words=int(T.size),
        incumbent=screen(T,m,edges,t,p,q,metric),fit=screen(pred,m,edges,t,p,q,metric),
        measured_toffoli_like_by_circuit=counts,lookup_toffoli_per_pass=sum(counts),
        measured_width_by_circuit=widths,qubit_cap=128,incumbent_lookup_toffoli=3556,
        cap_lookup_at_incumbent_lambda_and_Q=2682,
        scope='emitted circuit resources and chemistry necessary check; not a scored submission',
        canonical_start=opt.canonical,canonical_vector_error=canonical_error,
        word_sha256=hashlib.sha256(pred.tobytes()).hexdigest())
    if opt.local_circuits is not None:
        dst=opt.local_circuits
        if dst.exists() and any(dst.iterdir()): raise ValueError("refusing to overwrite circuit directory")
        dst.mkdir(parents=True,exist_ok=True)
        for k,c in enumerate(circuits):
            c.to_file(dst/f'angle_k_{k}.kmb',format='kmb')
        # The independent exact-word checker only needs the locally fitted words,
        # not a submission-ready factorization or any inherited binary circuits.
        np.savez(dst/'submission.npz',angle_words=pred.astype(int),tree_edges=edges)
    opt.out.write_text(json.dumps(result,indent=2)+'\n')
    print({k:result[k] for k in ('lookup_toffoli_per_pass','fit','incumbent')},flush=True)


if __name__=='__main__': main()

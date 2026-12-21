"""Exact fixed FeMoCo ANGLE circuit with truth-prefix Shannon windows."""

import argparse
import json
from pathlib import Path
import numpy as np
import kickmix as km
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER, word_register
from compact_qrom import bit_table
from banked_anf import anf_coefficients, output_basis, polynomial_product, rank_terms, indices
from compact_lookup_frontier import case, score_card, dfs_dims, mixed_count
from prefix_dfs import build_cached_prefix


def setup(delta, bits):
    rows = bit_table(delta, bits)
    n = (len(rows)-1).bit_length()
    output, changes = output_basis(rows)
    output = np.pad(output, ((0,(1<<n)-len(rows)),(0,0)))
    return n, output, changes


def windows(output, n, k):
    width = 1 << (n-k)
    return {p: anf_coefficients(v.reshape(width, -1)) for p,v in
            enumerate(output.reshape(1 << k,width,-1)) if np.any(v)}


def dims(n, d, k, l):
    m = n-k-l
    return n+d+(2**l-1-l)+(2**m-1)+max(0,k-1)+2


def counts(n,d,k,l,wb):
    m = n-k-l
    L,M = 1<<l,1<<m
    # Each live window contributes a shared clean cache and all necessary
    # internal prefix nodes are visited only once in the traversal.
    pref = {(depth, p >> (k-depth)) for p in wb for depth in range(2,k+1)}
    require = 2**l-1-l + len(pref) + len(wb)*(M-1)
    for f in wb.values():
        packed=np.packbits(f.reshape(M,L,d)[:,1:,:].transpose(2,0,1),axis=-1,bitorder="little")
        assert L<=64
        if packed.shape[-1]<8:
            packed=np.pad(packed,((0,0),(0,0),(0,8-packed.shape[-1])))
        word=np.ascontiguousarray(packed).view("<u8")[...,0]
        for rows in word:
            basis={}
            for v in rows.tolist():
                while v:
                    q=v.bit_length()
                    if q not in basis:
                        basis[q]=v
                        break
                    v^=basis[q]
            require+=(len(basis)+1)//2
    return dims(n,d,k,l),require


def build(delta,bits,k,l):
    n, output, changes = setup(delta,bits)
    d = output.shape[1]
    m = n-k-l
    assert 1 <= k <= n-l and dims(n,d,k,l)<=128
    L,M=1<<l,1<<m
    wb=windows(output,n,k)
    b=km.CircuitBuilder()
    selection=list(b.create_quantum_register(n,SELECTION_REGISTER))
    low,mid,high=selection[:l],selection[l:l+m],selection[l+m:]
    out=[q for j in range(delta.shape[1]) for q in b.create_quantum_register(bits,word_register(j))]
    cache0=list(b.alloc_qubits(L-1-l))
    cache1=list(b.alloc_qubits(M-1))
    prefix=list(b.alloc_qubits(k-1))
    u,v=b.alloc_qubits(2)
    for i,j in changes:
        b.cx(out[i],out[j])

    def toggle(target,wires):
        if wires:
            b.cx(km.array(wires),target)

    def cache(variables,buf,base=None):
        wires={} if base is None else {0:base}
        steps=[]
        dest=iter(buf)
        for i in range(1,1<<len(variables)):
            j=i&-i
            parent=i^j
            bit=variables[j.bit_length()-1]
            if parent==0 and base is None:
                wires[i]=bit
            else:
                q=next(dest)
                t=wires[parent],bit,q
                b.init_and(*t)
                steps.append(t)
                wires[i]=q
        return wires,steps

    lowmap,losteps=cache(low,cache0)
    def apply(base,f):
        himap,histeps=cache(mid,cache1,base)
        f=f.reshape(M,L,d)
        for j in range(d):
            highxor=sum(1<<int(i) for i in np.flatnonzero(f[:,0,j]))
            lowxor=0
            pending=None
            for uu,vv in rank_terms(f[:,1:,j].T):
                left=sum(1<<(int(i)+1) for i in uu)
                right=sum(1<<int(i) for i in vv)
                if pending is None:
                    pending=left,right
                    continue
                pl,pr=pending
                a=[lowmap[i] for i in indices(pl)]+[himap[i] for i in indices(right)]
                c=[lowmap[i] for i in indices(left)]+[himap[i] for i in indices(pr)]
                toggle(u,a);toggle(v,c)
                b.ccx(u,v,out[j])
                toggle(v,c);toggle(u,a)
                lowxor^=polynomial_product(pl,left)
                highxor^=polynomial_product(pr,right)
                pending=None
            if pending is not None:
                a=[lowmap[i] for i in indices(pending[0])]
                c=[himap[i] for i in indices(pending[1])]
                toggle(u,a);toggle(v,c)
                b.ccx(u,v,out[j])
                toggle(v,c);toggle(u,a)
            toggle(out[j],[himap[i] for i in indices(highxor)])
            toggle(out[j],[lowmap[i] for i in indices(lowxor)])
        for step in reversed(histeps):
            b.del_and(*step)

    def visit(depth,p,base):
        if depth==k:
            apply(base,wb[p])
            return
        bit=high[k-1-depth]
        for value in (0,1):
            child=(p<<1)|value
            if not any((q>>(k-depth-1))==child for q in wb):
                continue
            if value==0:
                b.x(bit)
            if depth==0:
                visit(1,child,bit)
            else:
                scratch=prefix[depth-1]
                triple=(base,bit,scratch)
                b.init_and(*triple)
                visit(depth+1,child,scratch)
                b.del_and(*triple)
            if value==0:
                b.x(bit)

    if wb:
        visit(0,0,None)
    for t in reversed(losteps):
        b.del_and(*t)
    for i,j in reversed(changes):
        b.cx(out[i],out[j])
    return b.finish_circuit()


def run(paths,jlist):
    result=[]
    for path in paths:
        shape,bits,w,g,err,metrics=case(path)
        n=(len(g)-1).bit_length()
        all_rows=[]
        for j in jlist:
            d=bits*j
            configs=[(k,l) for l in range(1,min(6,n-1)+1) for k in range(1,n-l+1)
                     if dims(n,d,k,l)<=128]
            dfs=[(l,k,*dfs_dims(n,d,l,k)) for l in range(1,min(6,n-1)+1) for k in range(n-l+1)]
            dfs=[(l,k,q,t*int(np.ceil(75/j))) for l,k,q,t in dfs if q<=128]
            if not configs or not dfs:
                continue
            totals={x:0 for x in configs}
            totals_ref=np.array([t for _,_,_,t in dfs],dtype=np.int64)
            for batch in batch_deltas(g,j):
                _,output,_=setup(batch,bits)
                win={k:windows(output,n,k) for k in set(k for k,l in configs)}
                f=anf_coefficients(output)
                for k,l in configs:
                    totals[k,l]+=counts(n,d,k,l,win[k])[1]
                for i,(l,k,q,t) in enumerate(dfs):
                    totals_ref[i]+=mixed_count(f,l,k)
            options=[score_card(shape,bits,j,t,dims(n,d,k,l),"Shannon",prefix=k,low=l)
                     for (k,l),t in totals.items()]
            options_ref=[score_card(shape,bits,j,int(tt),q,"R4 DFS",prefix=k,low=l)
                         for (l,k,q,t),tt in zip(dfs,totals_ref)]
            key=lambda row:row["proxy_lambda52"]
            all_rows.append((min(options,key=key),min(options_ref,key=key)))
        best,new_ref=tuple(min((v[k] for v in all_rows),key=lambda row:row["proxy_lambda52"]) for k in (0,1))
        ts,qs=[],[]
        for batch in batch_deltas(g,best["J"]):
            c=build(batch,bits,best["prefix"],best["low"])
            ts.append(c.operation_statistics().num_toffoli_like);qs.append(c.num_qubits)
        assert sum(ts)==best["angle_T_pass"] and max(qs)==best["angle_width"], (sum(ts),max(qs),best)
        row=dict(input=path.name, shape=shape,bits=bits,word_e2=metrics["error_2"],new=best,ref=new_ref)
        print(json.dumps(row),flush=True)
        result.append(row)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--J",type=int,nargs="+",default=[2,3,4,5,6,7,8,9,10,11,12])
    p.add_argument("paths",type=Path,nargs="+")
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.paths,a.J),indent=2)+"\n")

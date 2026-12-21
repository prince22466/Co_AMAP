"""Exact FeMoCo paired pages with physical high wire orientation per batch."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import kickmix as km
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas,SELECTION_REGISTER,word_register
from dfthcsos.verify import heuristic_costs, resource_costs, load_inputs, evaluate_words, score_from_metrics
from dfthcsos.scoreinfra.circuits import read_circuit_family
from compact_qrom import bit_table
from prefix_dfs import anf_coefficients, output_basis, polynomial_product, indices, rank_terms
from check_words import check
from paired_price import price

CAP=3355599588.3155375/(1.851791184745198+3.)

def permute_table(raw,l,order):
    """Logical address bit i of the high bank is physical bit order[i]."""
    n=(len(raw)-1).bit_length()
    if tuple(order)==tuple(range(n-l-1)):
        return raw
    assert sorted(order)==list(range(n-l-1))
    idx=np.arange(1<<n,dtype=np.int64)
    physical=idx&((1<<l)-1 | 1<<(n-1))
    for j,k in enumerate(order):
        physical|=((idx>>(l+j))&1)<<(l+k)
    pad=np.zeros((len(idx),raw.shape[1]),bool)
    pad[:len(raw)]=raw
    return pad[physical]


def build(delta,bits,l=6,k=1,order=None):
    raw=bit_table(delta,bits)
    n=(len(raw)-1).bit_length()
    if order is None:
        order=tuple(range(n-l-1))
    raw=permute_table(raw,l,order)
    a,d=raw.shape
    n=(a-1).bit_length()
    if not 1<=l<n-1 or not 1<=k<n-l-1:
        raise ValueError(f"shape {a}, low {l} and bank {k} violate sheet split")
    h=n-l-1
    m=h-k
    L,M=1<<l,1<<m
    nl=L-1-l
    width=n+d+nl+max(M-1,h)+k+2
    if width>128:
        raise ValueError(f"limit exceeds {width}")
    bigger=int(1<<(n-1))
    lower=raw[:bigger];upper=raw[bigger:]
    low_table,low_pairs=output_basis(lower)
    f=anf_coefficients(low_table).reshape(1<<h,L,d)
    b=km.CircuitBuilder()
    selection=b.create_quantum_register(n,SELECTION_REGISTER)
    words=[b.create_quantum_register(bits,word_register(j)) for j in range(delta.shape[1])]
    out=[q for word in words for q in word]
    alo,ahi=list(selection[:l]),[selection[l+i] for i in order];flag=selection[-1]
    bank_work=list(b.alloc_qubits(max(M-1,h)))
    low_work=list(b.alloc_qubits(nl));prefix=list(b.alloc_qubits(k))
    u,v=b.alloc_qubits(2)
    def toggle(target,features):
        if features:b.cx(km.array(features),target)
    def ctrl_cache(inputs,work,base=None):
        wires={} if base is None else {0:base}
        hist=[];it=iter(work)
        for mask in range(1,1<<len(inputs)):
            lsb=mask&-mask; child=inputs[lsb.bit_length()-1]; par=mask^lsb
            if par==0 and base is None:
                wires[mask]=child
            else:
                q=next(it);t=(wires[par],child,q)
                b.init_and(*t); hist.append(t); wires[mask]=q
        return wires,hist

    low,cached=ctrl_cache(alo,low_work)
    for i,j in low_pairs:b.cx(out[i],out[j])
    b.x(flag)
    pure_l=[0]*d
    def apply_bank(p,base):
        hi,hh=ctrl_cache(ahi[:m],bank_work,base)
        mf=f[p*M:(p+1)*M]
        for j in range(d):
            pure_h=sum(1<<i for i in np.flatnonzero(mf[:,0,j]).tolist())
            pending=None
            for uu,vv in rank_terms(mf[:,1:,j].T):
                left=sum(1<<(int(i)+1) for i in uu)
                right=sum(1<<int(i) for i in vv)
                if pending is None:
                    pending=(left,right);continue
                pl,pr=pending
                fs=[low[i] for i in indices(pl)]+[hi[i] for i in indices(right)]
                gs=[low[i] for i in indices(left)]+[hi[i] for i in indices(pr)]
                toggle(u,fs);toggle(v,gs);b.ccx(u,v,out[j]);toggle(v,gs);toggle(u,fs)
                pure_l[j]^=polynomial_product(pl,left)
                pure_h^=polynomial_product(pr,right)
                pending=None
            if pending is not None:
                pl,pr=pending;fs=[low[i] for i in indices(pl)];gs=[hi[i] for i in indices(pr)]
                toggle(u,fs);toggle(v,gs);b.ccx(u,v,out[j]);toggle(v,gs);toggle(u,fs)
            toggle(out[j],[hi[i] for i in indices(pure_h)])
        for t in reversed(hh):b.del_and(*t)
    def visit(p,base,remain,depth):
        apply_bank(p,base)
        for j in range(remain):
            cc=ahi[m+j]
            t=(base,cc,prefix[depth])
            b.init_and(*t)
            visit(p|(1<<j),prefix[depth],j,depth+1)
            b.del_and(*t)
    visit(0,flag,k,0)
    b.x(flag)
    for j,s in enumerate(pure_l):toggle(out[j],[low[i] for i in indices(s)])
    for i,j in reversed(low_pairs):b.cx(out[i],out[j])

    # Upper sheet: compute shared equality prefixes and treat their live
    # page predicates as disjoint features. Pair two mixed terms in one
    # Toffoli with exact low/low and high/high corrections as above.
    pages={}
    for p0 in range((len(upper)+L-1)//L):
        page0=np.zeros((L,d),bool)
        live=upper[p0*L:(p0+1)*L]
        page0[:len(live)]=live
        if page0.any():pages[p0]=page0

    def keys(pp):
        return sorted({(j,p>>(h-j)) for j in range(1,h+1) for p in pp})

    parts=[]
    cur=[]
    for p0 in pages:
        if len(keys(cur+[p0]))>len(bank_work):
            parts.append(cur)
            cur=[]
        cur.append(p0)
    if cur:parts.append(cur)
    for pp in parts:
        node={(0,0):flag}
        hist=[]
        for (j,p0),slot in zip(keys(pp),bank_work):
            pa=node[(j-1,p0>>1)]
            address=ahi[h-j]
            inv=not bool(p0&1)
            if inv:b.x(address)
            b.init_and(pa,address,slot)
            if inv:b.x(address)
            node[(j,p0)]=slot
            hist.append((pa,address,slot,inv))
        hi=[node[(h,p0)] for p0 in pp]
        packed,pairs=output_basis(np.concatenate([pages[p0] for p0 in pp]))
        ff=np.stack([anf_coefficients(x) for x in packed.reshape(len(pp),L,d)])
        for i,j in pairs:b.cx(out[i],out[j])
        for j in range(d):
            pure_h=sum(1<<p0 for p0 in np.flatnonzero(ff[:,0,j]).tolist())
            pure_l=0
            pending=None
            for uu,vv in rank_terms(ff[:,1:,j].T):
                left=sum(1<<(int(i)+1) for i in uu)
                right=sum(1<<int(i) for i in vv)
                if pending is None:
                    pending=(left,right);continue
                pl,pr=pending
                fs=[low[i] for i in indices(pl)]+[hi[i] for i in indices(right)]
                gs=[low[i] for i in indices(left)]+[hi[i] for i in indices(pr)]
                toggle(u,fs);toggle(v,gs);b.ccx(u,v,out[j]);toggle(v,gs);toggle(u,fs)
                pure_l^=polynomial_product(pl,left)
                # The page flags are mutually exclusive. Two sums of page
                # flags multiply to their intersection, with no AND needed.
                pure_h^=pr&right
                pending=None
            if pending is not None:
                pl,pr=pending
                fs=[low[i] for i in indices(pl)];gs=[hi[i] for i in indices(pr)]
                toggle(u,fs);toggle(v,gs);b.ccx(u,v,out[j]);toggle(v,gs);toggle(u,fs)
            toggle(out[j],[hi[i] for i in indices(pure_h)])
            toggle(out[j],[low[i] for i in indices(pure_l)])
        for i,j in reversed(pairs):b.cx(out[i],out[j])
        for pa,addr,slot,inv in reversed(hist):
            if inv:b.x(addr)
            b.del_and(pa,addr,slot)
            if inv:b.x(addr)
    for t in reversed(cached):b.del_and(*t)
    cc=b.finish_circuit()
    assert cc.num_qubits==width
    return cc

def choices(raw):
    n=(len(raw)-1).bit_length()
    a,d=raw.shape
    for l in (5,6):
        h=n-l-1
        for k in range(1,min(3,h-1)+1):
            m=h-k
            width=n+d+(1<<l)-1-l+max((1<<m)-1,h)+k+2
            if width>128:continue
            yield l,k,tuple(range(h))
            if l!=6:continue
            # Lower bank rank is invariant to permutations internal to
            # either high group. The two end-to-end orders leave room for
            # different upper prefix sharing without a 5! search.
            for cache in combinations(range(h),m):
                pref=tuple(i for i in range(h) if i not in cache)
                e=cache+pref
                if e!=tuple(range(h)):yield l,k,e
                yield l,k,cache[::-1]+pref[::-1]


def plan(words,bits,shape,J=5):
    raw=[bit_table(x,bits) for x in batch_deltas(words,J)]
    vs=[]
    for a in raw:
        best=None
        for l,k,o in choices(a):
            p=price(permute_table(a,l,o),l,k)
            if p is None:continue
            op=(p[0],p[1],l,k,o)
            if best is None or op<best:
                best=op
        if best is None:raise ValueError("No exact lookup under cap")
        vs.append(best)
    n=(len(words)-1).bit_length()
    he=heuristic_costs(76,*shape,bits)
    peak=max(v[1] for v in vs)
    total=sum(v[0] for v in vs)
    scoreq=he["persistent_qubits"]+J*bits+max(he["temporary_qubits"],peak-n-J*bits)
    bill=(he["toffoli"]+2*total)*scoreq
    return dict(shape=list(shape),J=J,angles_T_pass=total,angle_Q=peak,scored_Q=scoreq,
                cost_TQ=bill,lambda_cap=CAP/bill,batches=vs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--J",nargs="+",type=int,default=[5])
    p.add_argument("--emit",action="store_true",help="Emit winner and run all dirty checks.")
    a=p.parse_args()
    d=dict(np.load(a.archive,allow_pickle=False));bits=int(d["bits"]);table=d["actual"]
    sha=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    a.out.mkdir(parents=True,exist_ok=False)
    plans=sorted([plan(table,bits,d["w"].shape,j) for j in a.J],key=lambda q:q["cost_TQ"])
    rec=dict(archive_sha256=sha,plans=plans,checks=0,scope="Fixed FeMoCo lookup, not official verification.")
    best=plans[0]
    print(best,flush=True)
    (a.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    if a.emit:
        J=best["J"]
        np.savez_compressed(a.out/"submission.npz",angle_words=table)
        for i,(delta,(T,Q,L,K,O)) in enumerate(zip(batch_deltas(table,J),best["batches"])):
            c=build(delta,bits,L,K,O)
            assert int(c.operation_statistics().num_toffoli_like)==T and c.num_qubits==Q
            c.to_file(a.out/f"angle_k_{i}.kmb",format="kmb")
        check(a.out,seed=52144)
        n=(len(table)-1).bit_length()
        rec.update(checks=len(best["batches"])*8*(1<<n))
        if "H2_I" in d:
            inp=load_inputs(a.archive)
            r=resource_costs(inp,read_circuit_family(a.out),bits,2*best["angles_T_pass"])
            assert r["angles_within_cap"] and r["toffoli"]*r["qubits"]==best["cost_TQ"]
            m=evaluate_words(inp,table,d["tree_edges"],bits)
            rec.update(exact_resource_api=r,metrics=m,pre_rejection_cost=m["lambda_eff"]*best["cost_TQ"],
                       word_accuracy_and_resource_gates_pass=bool(np.isfinite(score_from_metrics(m,r))))
        (a.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
        print(rec,flush=True)

if __name__=="__main__":
    main()

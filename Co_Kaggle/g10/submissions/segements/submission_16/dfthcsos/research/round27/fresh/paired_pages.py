"""Exact FeMoCo lookup: dense lower sheet and jointly paired sparse pages."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import kickmix as km
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas,SELECTION_REGISTER,word_register
from dfthcsos.verify import heuristic_costs, resource_costs, load_inputs, evaluate_words, score_from_metrics
from dfthcsos.scoreinfra.circuits import read_circuit_family
from compact_qrom import bit_table
from prefix_dfs import anf_coefficients, output_basis, polynomial_product, indices, rank_terms
from check_words import check

CAP=3355599588.3155375/(1.851791184745198+3.)

def build(delta,bits,l=6,k=1):
    raw=bit_table(delta,bits)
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
    alo,ahi=list(selection[:l]),list(selection[l:-1]);flag=selection[-1]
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

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--J",type=int,default=5);p.add_argument("--L",type=int,default=6)
    p.add_argument("--K",type=int,default=1);p.add_argument("--no-dirty",action="store_true")
    a=p.parse_args()
    d=dict(np.load(a.archive,allow_pickle=False));bits=int(d["bits"]);table=d["actual"]
    dim=d["w"].shape;a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/"submission.npz",angle_words=table)
    vals=[]
    for i,delta in enumerate(batch_deltas(table,a.J)):
        c=build(delta,bits,a.L,a.K)
        norm=int(c.operation_statistics().num_toffoli_like)
        vals.append((norm,int(c.num_qubits)))
        c.to_file(a.out/f"angle_k_{i}.kmb",format="kmb")
        print(i,vals[-1],flush=True)
    if not a.no_dirty:check(a.out,seed=52144)
    n=(len(table)-1).bit_length()
    he=heuristic_costs(76,*dim,bits)
    fixed=he["toffoli"]
    tp=sum(u[0] for u in vals)
    peak=max(u[1] for u in vals)
    scored=he["persistent_qubits"]+a.J*bits+max(he["temporary_qubits"],peak-n-a.J*bits)
    cost_tq=(fixed+2*tp)*scored
    rc=dict(archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),shape=list(dim),
        bits=bits,J=a.J,L=a.L,K=a.K,peak_Q=peak,scored_Q=scored,angle_T_pass=tp,
        fixed_T=fixed,total_T=fixed+2*tp,cost_TQ=cost_tq,lambda_cap=CAP/cost_tq,
        scope="Fixed FeMoCo lookup only, no full verifier claim",batches=vals,
        live_addresses=len(table),checks=0 if a.no_dirty else len(vals)*8*(1<<n))
    if "H2_I" in d:
        inputs=load_inputs(a.archive)
        verified=resource_costs(inputs,read_circuit_family(a.out),bits,2*tp)
        assert verified["toffoli"]==fixed+2*tp and verified["qubits"]==scored and verified["angles_within_cap"]
        m=evaluate_words(inputs,table,d["tree_edges"],bits)
        rc.update(metrics=m,exact_resource_api=verified,
                  measured_prerejection_cost=m["lambda_eff"]*cost_tq,
                  word_accuracy_and_resource_gates_pass=bool(np.isfinite(score_from_metrics(m,verified))))
    (a.out/"receipt.json").write_text(json.dumps(rc,indent=2)+"\n")
    print(rc,flush=True)
if __name__=="__main__":
    main()

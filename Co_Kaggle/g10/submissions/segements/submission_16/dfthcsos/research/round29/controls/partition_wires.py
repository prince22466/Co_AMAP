"""Fixed FeMoCo lookup: move physical wires across the low/high partition.

Based on R28 oriented_pages exact emitter. The only emitter change is a
bijection of the address axes, carried through both truth table and actual
named selection wires. No data words and no physical models are changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from oriented_pages import (km, SELECTION_REGISTER, word_register, bit_table,
    permute_table,output_basis,anf_coefficients,rank_terms,indices,polynomial_product,
    plan,price,batch_deltas,check,heuristic_costs,resource_costs,load_inputs,
    evaluate_words,read_circuit_family,score_from_metrics,CAP)


def permute_address(raw,order):
    n=(len(raw)-1).bit_length()
    if tuple(order)==tuple(range(n)):
        return raw
    assert sorted(order)==list(range(n))
    ix=np.arange(1<<n,dtype=np.int64)
    old=np.zeros(len(ix),dtype=np.int64)
    for logical,physical in enumerate(order):
        old|=((ix>>logical)&1)<<physical
    keep=np.zeros((len(ix),raw.shape[1]),bool)
    keep[:len(raw)]=raw
    return keep[old]


def build(delta,bits,l=6,k=1,order=None,wire_order=None):
    raw=bit_table(delta,bits)
    n=(len(raw)-1).bit_length()
    if wire_order is None:
        wire_order=tuple(range(n))
    raw=permute_address(raw,wire_order)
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
    alo,ahi=[selection[wire_order[i]] for i in range(l)],[selection[wire_order[l+i]] for i in order];flag=selection[wire_order[-1]]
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

def search(words,bits,shape,J=5):
    control=plan(words,bits,shape,J)
    raws=[bit_table(x,bits) for x in batch_deltas(words,J)]
    found=[]
    for j,(raw,(T,Q,L,K,O)) in enumerate(zip(raws,control["batches"])):
        n=(len(raw)-1).bit_length()
        exact0=tuple(range(n));best=(T,Q,exact0)
        for a in range(L):
            for b in range(L,n-1):  # preserve sparse upper sheet
                seq=list(exact0);seq[a],seq[b]=seq[b],seq[a]
                seq=tuple(seq)
                x=price(permute_table(permute_address(raw,seq),L,O),L,K)
                if x is None:continue
                t,q=x
                cand=(int(t),int(q),seq)
                # Keep the no-change control for ties.
                if cand[:2]<best[:2]:
                    best=cand
        print(j,T,best,flush=True)
        found.append(dict(batch=j,control_T=T,T=best[0],Q=best[1],L=L,K=K,
                          high_orientation=list(O),wire_order=list(best[2])))
    n=(len(words)-1).bit_length()
    pr=heuristic_costs(76,*shape,bits)
    peak=max(x["Q"] for x in found)
    t=sum(x["T"] for x in found)
    q=pr["persistent_qubits"]+J*bits+max(pr["temporary_qubits"],peak-n-J*bits)
    bill=(pr["toffoli"]+2*t)*q
    return control,found,dict(angle_T_pass=t,peak_Q=peak,scored_Q=q,
                             total_T=pr["toffoli"]+2*t,TQ=bill,lambda_cap=CAP/bill)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path);ap.add_argument("out",type=Path)
    ap.add_argument("--J",type=int,default=5)
    ap.add_argument("--emit",action="store_true")
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    d=np.load(a.archive,allow_pickle=False);bits=int(d["bits"]);table=d["actual"]
    sha=hashlib.sha256(a.archive.read_bytes()).hexdigest()
    old,batches,best=search(table,bits,d["w"].shape,a.J)
    rec=dict(archive_sha256=sha,control_plan=old,batches=batches,best=best,
             scope="static fixed FeMoCo circuit census unless exact emission performed")
    dest=a.out/"receipt.json"
    dest.write_text(json.dumps(rec,indent=2)+"\n")
    if a.emit:
        np.savez_compressed(a.out/"submission.npz",angle_words=table)
        for row,delta in zip(batches,batch_deltas(table,a.J)):
            c=build(delta,bits,row["L"],row["K"],row["high_orientation"],row["wire_order"])
            assert c.num_qubits==row["Q"] and int(c.operation_statistics().num_toffoli_like)==row["T"]
            c.to_file(a.out/f"angle_k_{row['batch']}.kmb",format="kmb")
        check(a.out,seed=52144)
        n=(len(table)-1).bit_length()
        rec["checks"]=len(batches)*8*(1<<n)
        if "H2_I" in d:
            inp=load_inputs(a.archive)
            r=resource_costs(inp,read_circuit_family(a.out),bits,2*best["angle_T_pass"])
            assert r["angles_within_cap"] and r["toffoli"]*r["qubits"]==best["TQ"]
            m=evaluate_words(inp,table,d["tree_edges"],bits)
            rec.update(exact_resource_api=r,metrics=m,pre_rejection_cost=m["lambda_eff"]*best["TQ"],
                       word_accuracy_and_resource_gates_pass=bool(np.isfinite(score_from_metrics(m,r))))
        rec["scope"]="Exact isolated lookup checks, not full official acceptance"
        dest.write_text(json.dumps(rec,indent=2)+"\n")
    print(best,flush=True)


if __name__=="__main__":
    main()

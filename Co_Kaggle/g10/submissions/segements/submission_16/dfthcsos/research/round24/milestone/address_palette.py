"""Screen one-hot bank-local XOR palettes on the original R19 FeMoCo archive.

Only the circuit implementation is varied. No change to physical arrays, angles,
submission words, constants, cost model, or official verification.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from functools import lru_cache
import json
import math
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.verify import heuristic_costs
from compact_qrom import bit_table

S14=3355599588.3155375
R19=1.851791184745198
R19_LAMBDA=49.40245515568828
SCORE_CAP=S14/(R19+3)


def pack(table):
    p=np.packbits(table, axis=-1, bitorder="little")
    return [int.from_bytes(a.tobytes(),"little") for a in p]


def bits(x):
    while x:
        l=x&-x
        yield l.bit_length()-1
        x^=l


def gf2_rank(rows):
    basis={}
    for v in rows:
        while v:
            p=v.bit_length()
            a=basis.get(p,0)
            if a==0:
                basis[p]=v
                break
            v^=a
    return len(basis)


def gf2_factor(rows):
    """Output masks t and per row combination of masks in t."""
    basis={}; generators=[]; selectors=[]
    for v in rows:
        m=0
        while v:
            p=v.bit_length()
            if p not in basis:
                one=1<<len(generators)
                basis[p]=(v,one)
                generators.append(v)
                m^=one
                break
            a,b=basis[p]
            v^=a;m^=b
        selectors.append(m)
    return generators,selectors


def anf(v):
    v=v.copy()
    for j in range((len(v)-1).bit_length()):
        k=1<<j
        for i in range(len(v)):
            if i&k:v[i]^=v[i^k]
    return v


@lru_cache(maxsize=None)
def permute_index(n,lo):
    hi=[j for j in range(n) if j not in lo]
    perm=tuple(lo)+tuple(hi)
    return perm,np.array([sum(((a>>j)&1)<<i for j,i in enumerate(perm))
                          for a in range(1<<n)],dtype=np.int64)


def bank_matrices(padded,n,lo):
    perm,index=permute_index(n,lo)
    size=1<<len(lo)
    blocks=np.asarray(padded,dtype=object)[index].reshape(-1,size).tolist()
    centers=[block[0] for block in blocks]
    matrices=[tuple(y^block[0] for y in block) for block in blocks]
    return perm,centers,matrices


def rank_dist(a,b):
    return gf2_rank(x^y for x,y in zip(a,b,strict=True))


def palette_envelope(matrices):
    """A proved LB via disjoint pairs, and constructible UB via four centers."""
    n=len(matrices)
    learned_bank_ids=sorted({0,n//4,n//2,n-1})
    best=[]
    for j in learned_bank_ids:
        best.append((sum(rank_dist(matrices[j],a) for a in matrices),j))
    upper,center=min(best)
    # Triangle inequality holds for the matrix rank metric. No probabilistic
    # coverage claim: each exact perfect matching gives a standalone bound.
    bounds=[]
    for sep in (1,n>>1,n>>2):
        if sep:
            bounds.append(sum(rank_dist(a,matrices[j^sep]) for j,a in enumerate(matrices)
                              if (j^sep)>j))
    lower=max(bounds)
    if len(matrices[0])==2:
        # Exact for the one-bit cut, not only the pair-rank relaxation.
        hist=Counter(m[1] for m in matrices)
        key,count=hist.most_common(1)[0]
        lower=upper=n-count
        center=next(i for i,m in enumerate(matrices) if m[1]==key)
    assert lower<=upper
    return lower,upper,center,bounds


def topology(n,d,l):
    h=n-l
    fixed=(1<<l)-1-l + (1<<h)-2
    q=n+d+(1<<l)-1-l+h-1+1
    return q,fixed


def build(padded,n,j,brot,lo,center_index):
    import kickmix as km
    from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER,word_register
    l=len(lo)
    perm,centers,matrices=bank_matrices(padded,n,lo)
    center=matrices[center_index]
    b=km.CircuitBuilder()
    a=list(b.create_quantum_register(n,SELECTION_REGISTER))
    low=[a[i] for i in perm[:l]]
    high=[a[i] for i in reversed(perm[l:])]
    out=[q for i in range(j) for q in b.create_quantum_register(brot,word_register(i))]
    h=n-l
    low_s=list(b.alloc_qubits((1<<l)-1-l))
    high_s=list(b.alloc_qubits(h-1))
    u=b.alloc_qubits(1)[0]
    low_regs={}
    cache=[]
    next_s=iter(low_s)
    for m in range(1,1<<l):
        k=m&-m
        bit=low[k.bit_length()-1]
        r=m^k
        if not r:
            low_regs[m]=bit
        else:
            q=next(next_s)
            hop=(low_regs[r],bit,q)
            b.init_and(*hop)
            cache.append(hop)
            low_regs[m]=q
    def fanout(control,mask):
        for i in bits(mask):
            b.cx(control,out[i])
    for m,mask in enumerate(anf(list(center))):
        if m:
            fanout(low_regs[m],mask)
        elif mask:
            raise AssertionError("Low reference is not zero.")
    def emit(flag,k):
        fanout(flag,centers[k])
        rows=[x^y for x,y in zip(matrices[k],center,strict=True)]
        gens,sel=gf2_factor(rows)
        polynomials=anf(sel)
        for t,mask in enumerate(gens):
            active=[low_regs[m] for m,s in enumerate(polynomials) if (s>>t)&1]
            assert active and polynomials[0]==0
            active_out=list(bits(mask))
            p=out[active_out[0]]
            for q in active:b.cx(q,u)
            for i in active_out[1:]:b.cx(p,out[i])
            b.ccx(flag,u,p)
            for i in reversed(active_out[1:]):b.cx(p,out[i])
            for q in reversed(active):b.cx(q,u)
    def visit(flag,depth,k):
        if depth==h:
            emit(flag,k)
            return
        t=high[depth]
        q=high_s[depth-1]
        b.x(t)
        b.init_and(flag,t,q)
        b.x(t)
        visit(q,depth+1,k*2)
        b.cx(flag,q)
        visit(q,depth+1,k*2+1)
        b.del_and(flag,t,q)
    b.x(high[0])
    visit(high[0],1,0)
    b.x(high[0])
    visit(high[0],1,1)
    for hop in reversed(cache):
        b.del_and(*hop)
    return b.finish_circuit()


def stack(scored_width, n, j,brot,fixed_q,persistent):
    return persistent+j*brot+max(fixed_q,scored_width-n-j*brot)


def selftest():
    from tempfile import TemporaryDirectory
    from check_words import check
    rng=np.random.default_rng(86453019)
    for n,live,j,brot,l in ((3,7,5,4,1),(4,16,5,4,2),(7,111,5,5,3)):
        words=rng.integers(0,1<<brot,(live,75),dtype=np.int64)
        lo=tuple(list(range(0,n,2))[:l])
        with TemporaryDirectory() as t:
            tmp=Path(t)
            np.savez(tmp/"submission.npz",angle_words=words)
            for i,bat in enumerate(batch_deltas(words,j)):
                padded=pack(bit_table(bat,brot))+[0]*((1<<n)-live)
                _,_,ms=bank_matrices(padded,n,lo)
                lower,upper,center,bounds=palette_envelope(ms)
                assert max(bounds)<=lower and lower<=upper
                out=build(padded,n,j,brot,lo,center)
                q,f=topology(n,j*brot,l)
                assert out.num_qubits==q
                assert out.operation_statistics().num_toffoli_like==upper+f
                out.to_file(tmp/f"angle_k_{i}.kmb",format="kmb")
            check(tmp,seed=17857)
    print("Three synthetic full XOR, padding, gate-count and workspace controls passed.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path,nargs="?")
    parser.add_argument("out",type=Path,nargs="?")
    parser.add_argument("--selftest",action="store_true")
    args=parser.parse_args()
    if args.selftest:
        selftest()
        if args.archive is None:return
    with np.load(args.archive,allow_pickle=False) as d:
        table,shape=(d["angle_words"],d["W"].shape)
        assert np.all(d["W"]!=0)
    n=(len(table)-1).bit_length()
    b=10
    official=heuristic_costs(76,*shape,b)
    cases=[]
    for j in range(1,12):
        raw=[bit_table(x,b) for x in batch_deltas(table,j)]
        packed=[pack(t)+[0]*((1<<n)-len(table)) for t in raw]
        signatures=[gf2_rank(x) for x in packed]
        unique=[len(set(x[:len(table)])) for x in packed]
        for l in range(1,7):
            q,fixed=topology(n,j*b,l)
            for label,lo in (("low",tuple(range(l))),("high",tuple(range(n-l,n))),
                             ("even",tuple(range(0,n,2))[:l])):
                subtotal=[]; details=[]
                for x in packed:
                    _,_,ms=bank_matrices(x,n,lo)
                    lower,upper,center,bounds=palette_envelope(ms)
                    subtotal.append((lower,upper))
                    details.append([lower,upper,center,*bounds])
                fixed_q=official["temporary_qubits"]
                scored_q=stack(q,n,j,b,fixed_q,official["persistent_qubits"])
                lookup_cap=math.floor((SCORE_CAP/(R19_LAMBDA*scored_q)-official["toffoli"])/2)
                lower,upper=np.sum(subtotal,axis=0).tolist()
                rec=dict(J=j,l=l,cut=label,lo=list(lo),peak_ANGLE_q=q,scored_Q=scored_q,
                         fits_emitter_qubit_cap=q<=128,number_of_batches=len(packed),cap_T_pass=lookup_cap,required_rank_T_pass=lower,
                         explicit_T_pass=upper+fixed*len(packed),core_T_pass=upper,
                         selector_and_cache_cost_per_batch=fixed,
                         proved_optimistic_score_floor=R19_LAMBDA*scored_q*(official["toffoli"]+2*lower),
                         explicit_cost_if_verified=R19_LAMBDA*scored_q*(official["toffoli"]+2*(upper+fixed*len(packed))),
                         distinct_active_delta_signatures=unique,output_rank=signatures,
                         details=details)
                cases.append(rec)
        print(j,min((c["proved_optimistic_score_floor"],c["required_rank_T_pass"],c["cut"],c["l"])
                    for c in cases if c["J"]==j),flush=True)
    argmin_lb=min(cases,key=lambda z:z["proved_optimistic_score_floor"])
    argmin_ub=min((c for c in cases if c["fits_emitter_qubit_cap"]),key=lambda z:z["explicit_cost_if_verified"])
    mix=[]
    for j in range(1,12):
        subset=[c for c in cases if c["J"]==j]
        lb=sum(min(c["details"][b][0] for c in subset)
               for b in range(subset[0]["number_of_batches"]))
        q=631+10*j
        mix.append(dict(J=j,scored_Q=q,lower_T_pass=lb,
                        score_floor=R19_LAMBDA*q*(official["toffoli"]+2*lb)))
    result=dict(scope=__doc__,baselines=dict(S14=S14,R19=R19,normalization=R19_LAMBDA,
         forward_ANGLE_T=22691,whole_milestone_cost_cap=SCORE_CAP),
         archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
         shape=shape,rows=len(table),exact_RB_unique_words=len(np.unique(table[76:],axis=0)),
         evaluated_architectures=len(cases),screen_floor=argmin_lb,constructible_best=argmin_ub,
         optimistic_cap_survivors=sum(x["proved_optimistic_score_floor"]<=SCORE_CAP for x in cases),
         per_batch_mixed_cut_relaxation=mix,
         all_cases=cases)
    columns=[k for k in cases[0] if k not in ("details","distinct_active_delta_signatures","output_rank")]
    result["all_cases_columns"]=columns
    result["all_cases"]=[[c[k] for k in columns] for c in cases]
    out_lines=[json.dumps({k:v for k,v in result.items() if k!="all_cases"},indent=2)[:-2]+",",
        '  "all_cases": [', ",\n".join("    "+json.dumps(c,separators=(",",":")) for c in result["all_cases"]),
        "  ]", "}", ""]
    args.out.write_text("\n".join(out_lines))
    assert json.loads(args.out.read_text()) == json.loads(json.dumps(result))
    print("Best proved screen floor",argmin_lb,flush=True)
    print("Best constructive count",argmin_ub,flush=True)


if __name__=="__main__":
    main()

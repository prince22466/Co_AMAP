"""Fixed FeMoCo R27 diagnostic: spend exact lookup budget on window exceptions.

No submission and no official score. Inputs are Round 6 diagnostic archives.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.verify import evaluate_words
from compact_lookup_frontier import score_card, dfs_dims
from prefix_dfs import build_cached_prefix
from window_templates import case, project, resource_rows, metrics_reader, L, J


def rank(rows):
    # Remove low-at-zero and high-at-zero by double anchoring. The mixed
    # Möbius transforms are invertible on the remaining rows and columns.
    first = rows[0]
    basis = {}
    for value in rows[1:]:
        v = value ^ first
        if v & 1:
            v ^= (1<<64)-1
        while v:
            lead = v.bit_length()
            if lead not in basis:
                basis[lead] = v
                break
            v ^= basis[lead]
    return len(basis)


def pack(words, bits):
    n,c = words.shape
    B = -(-c // J)
    data = np.pad(words, ((0, (1 << (n - 1).bit_length()) - n), (0,B*J-c)))
    data = data.T.reshape(B,J,-1,64)
    return np.packbits((data[...,None,:] >> np.arange(bits - 1)[None,:,None]) & 1,
                       axis=-1,bitorder="little").view("<u8")[...,0].copy()


def unpack(data, n, c):
    B,j,H,D = data.shape
    wide = np.unpackbits(data[...,None].view(np.uint8),axis=-1,bitorder="little")
    angle = np.sum(wide * (1<<np.arange(D))[None,None,None,:,None],axis=-2)
    angle += (angle & (1<<(D-1))) << 1
    return angle.reshape(B*j,-1)[:c,:n].T


def arrays(data):
    a = data.transpose(0,1,3,2).tolist()
    d = [[[[u^v for u,v in zip(a[i][j][b],a[i-1][j][b])] if i else a[i][j][b].copy()
           for b in range(len(a[0][0]))] for j in range(len(a[0]))] for i in range(len(a))]
    ranks = [[[rank(out) for out in lane] for lane in batch] for batch in d]
    return a,d,ranks


def greedy(native, base, cap, length, cache, real_cols):
    tgt,_,_ = arrays(native)
    original,delta,ranks = arrays(base)
    B,j,D,H = base.shape[0],base.shape[1],base.shape[-1],base.shape[2]
    base_t = cache + sum((r+1)//2 for a in ranks for x in a for r in x)
    t = base_t
    accepted=[]

    def residual(i,k,b,h):
        return original[i][k][b][h]^tgt[i][k][b][h]

    def patch(a,e,k,b,h):
        rr=[residual(i,k,b,h) for i in range(a,e)]
        if len(rr)==1:
            return rr[0]
        if len(rr)==2:
            return rr[0]&rr[1]
        if len(rr)==3:
            return (rr[0]&rr[1]) | (rr[0]&rr[2]) | (rr[1]&rr[2])
        raise ValueError("supported consecutive runs are 1, 2, or 3")

    for sweep in range(2):
        ranked=[]
        for a in range(B):
            for e in range(a+1, min(a+length,B)+1):
                for k in range(j):
                    if (e-1)*J+k >= real_cols:
                        continue
                    for b in range(D):
                        for h in range(H):
                            p=patch(a,e,k,b,h)
                            if p:
                                gain=sum(residual(i,k,b,h).bit_count() -(residual(i,k,b,h)^p).bit_count()
                                         for i in range(a,e))
                                if gain:
                                    ranked.append((-gain,a,e,k,b,h))
        for _,a,e,k,b,h in sorted(ranked):
            p = patch(a,e,k,b,h)
            if not p:
                continue
            gain=sum(residual(i,k,b,h).bit_count() -(residual(i,k,b,h)^p).bit_count()
                     for i in range(a,e))
            assert gain>0
            edges=[a,e] if e<B else [a]
            old=[ranks[i][k][b] for i in edges]
            for i in edges:
                delta[i][k][b][h]^=p
            new=[rank(delta[i][k][b]) for i in edges]
            assert all(abs(n-o)<=1 for o,n in zip(old,new,strict=True))
            change=sum((n+1)//2-(o+1)//2 for o,n in zip(old,new,strict=True))
            if t+change>cap:
                for i in edges:
                    delta[i][k][b][h]^=p
                continue
            for i in range(a,e):
                original[i][k][b][h]^=p
            for i,r in zip(edges,new,strict=True):
                ranks[i][k][b]=r
            t+=change
            accepted.append((e-a,gain,change,p.bit_count()))
    out=np.asarray(original,dtype=np.uint64).transpose(0,1,3,2).copy()
    a2,d2,r2=arrays(out)
    assert a2==original and d2==delta and r2==ranks
    return out,base_t,t,accepted


def mismatch(words, ref, bits):
    xor=words^ref
    return sum(int(np.count_nonzero(xor>>b&1)) for b in range(bits))


def run(path,folder,emit):
    shape,bits,_,g,_,native=case(path)
    k=3 if bits==5 else 1
    base=project(g,bits,range(bits-1),k)[k]
    np.testing.assert_array_equal(g,unpack(pack(g,bits),*g.shape))
    np.testing.assert_array_equal(base,unpack(pack(base,bits),*g.shape))
    base_resource=resource_rows(base,bits,shape)[0]
    cap=base_resource["cap_at_lambda52"]
    n=(len(g)-1).bit_length()
    q,cache=dfs_dims(n,J*bits,L,0)
    cache *= -(-g.shape[1]//J)
    assert q==base_resource["angle_width"]
    inp,edges=metrics_reader(path)
    base_e2=evaluate_words(inp,base,edges,bits)["error_2"]
    base_dist=mismatch(base,g,bits)
    result=[]
    print(json.dumps({"bits":bits,"K":k,"base_E2":base_e2,"base_hamming":base_dist,
                      "base_T":base_resource["angle_T_pass"],"cap":cap}),flush=True)
    for length in (1,3):
        packed,base_t,safe_t,steps=greedy(pack(g,bits),pack(base,bits),cap,length,cache,g.shape[1])
        out=unpack(packed,*g.shape)
        e2=evaluate_words(inp,out,edges,bits)["error_2"]
        res=resource_rows(out,bits,shape,compile=True)
        measured=res[0]["angle_T_pass"]
        assert measured<=safe_t<=cap, (bits,length,measured,safe_t,cap)
        assert base_resource["angle_T_pass"]<=base_t
        counts={str(l):sum(1 for p in steps if p[0]==l) for l in range(1,length+1)}
        final_dist=mismatch(out,g,bits)
        variant=dict(max_run=length,patches=counts,exact_e2_ha=e2,hamming=final_dist,
                     fraction_displayed_hamming_restored=(base_dist-final_dist)/base_dist,
                     forward_t=measured,base_uncompressed_t=base_t,uncompressed_t=safe_t,
                     modeled_hamming_gain=sum(s[1] for s in steps),resources=res,
                     exact_emitter_resource_parity=True)
        result.append(variant)
        print(json.dumps({"bits":bits,**{k:v for k,v in variant.items() if k!="resources"}}),flush=True)
        if emit and length==3:
            d=folder/f"b{bits}-windows"
            d.mkdir()
            np.savez_compressed(d/"submission.npz",angle_words=out)
            for i,words in enumerate(batch_deltas(out,J)):
                circ=build_cached_prefix(words,bits,L,0,compress_output=True)
                circ.to_file(d/f"angle_k_{i}.kmb",format="kmb")
            from check_words import check
            check(d,seed=9349)
            variant["exhaustive_xor_twice_dirty_padding"]="PASS"
    return dict(shape=list(shape),bits=bits,k=k,file=path.name,scope=__doc__,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                baseline_hamming=base_dist,baseline_e2_ha=base_e2,native_e2_ha=native["error_2"],
                baseline_resources=base_resource,variants=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--emit",action="store_true")
    p.add_argument("paths",type=Path,nargs="+")
    a=p.parse_args()
    res=[]
    for src in a.paths:
        res.append(run(src,a.out.parent,a.emit))
        a.out.write_text(json.dumps(res,allow_nan=False,indent=2)+"\n")

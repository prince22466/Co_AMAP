"""Dense low-bit sign atlas with per-window magnitude seeds for fixed FeMoCo."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words
from quantized_pursuit import read_target, quantize
from spectral_frames import chart_fit
from precision_headroom import best_layout
from group_witness import witness
from decoded_support import exact_support, floors

def magnitude_pool(t,pair,k):
    n=len(t)
    vals, columns=eigh(t,subset_by_index=(n-k,n-1),check_finite=False)
    matrices=pair.unpack(columns.T[::-1])
    v, u=np.linalg.eigh(matrices)
    score=(vals[::-1,None]**.45)*np.abs(v)
    index=np.argsort(-score.ravel(),kind="stable")
    f=np.abs(u.transpose(0,2,1).reshape(-1,pair.n)[index[:256]])
    score=score.ravel()[index[:256]]
    return f,score


def choose(pool,score,n):
    """Farthest-angle seeds subject to an inexpensive molecular merit weight."""
    selected=[0]
    cosines=pool@pool[0]
    for _ in range(1,n):
        priority=(1-cosines**2)*score**.55
        priority[selected]=-np.inf
        index=int(np.argmax(priority))
        selected.append(index)
        cosines=np.maximum(cosines,pool@pool[index])
    return pool[selected],selected


def table(seeds,codes,edges,one,bits,r,b):
    # For child labels with binary physical sign codes, changes are edge-local:
    # angle'=(sign(parent)*sign(child))*angle, preserving absolute amplitudes.
    n=len(edges)+1
    idx=np.arange(n,n+r*b)
    hi,lo=np.divmod(idx,64)
    nz=bits-1
    mag, decoded=quantize(seeds,edges,bits)
    code=codes[hi]
    parity=np.asarray([int(i).bit_count()%2 for i in range(64)],int)
    sign=1-2*parity[lo[:,None] & code]
    edge_sign=sign[:,edges[:,0]]*sign[:,edges[:,1]]
    words=(mag[hi]*edge_sign)%(1<<bits)
    orbitals=reconstruct_u_vectors(words/(1<<nz),edges)
    expected=decoded[hi]*(sign*sign[:,:1])
    np.testing.assert_allclose(orbitals,expected,rtol=0.,atol=2e-14)
    return np.vstack([one,words]),orbitals.reshape(r,b,n)


def stacked_codes(mode, rng,n):
    if mode=="onebit":
        return np.tile(np.arange(n)%64,(16,1))
    if mode=="shared":
        code=rng.permutation(np.tile(np.arange(64),2))[:n]
        return np.tile(code,(16,1))
    if mode=="per_window":
        return np.stack([rng.permutation(np.tile(np.arange(64),2))[:n] for _ in range(16)])
    raise ValueError(mode)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("control",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--modes",nargs="+",default=["onebit","shared","per_window"])
    p.add_argument("--skip-fit",action="store_true")
    p.add_argument("--sweeps",type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(a.s14)
    with np.load(a.control,allow_pickle=False) as dat:
        one=dat["actual"][:76]<<(8-int(dat["bits"]))
        np.testing.assert_array_equal(edges,dat["tree_edges"])
    r,b,c=135,7,3; bits=8
    pool,s=magnitude_pool(t,pair,64)
    seeds,selected=choose(pool,s,16)
    receipt=dict(scope=__doc__,s14=sha(a.s14),onebody_source=sha(a.control),seed_ids=selected,arms=[])
    for mode in a.modes:
        rng=np.random.default_rng(535711)
        codes=stacked_codes(mode,rng,pair.n)
        words,u=table(seeds,codes,edges,one,bits,r,b)
        f=pair.feature(u)
        physical=exact_support(words[76:],edges,bits).reshape(r,b,pair.n)
        counts=floors(t,pair.i,pair.j,physical)
        lower=counts["group_exact_support_floor_Ha"]
        # Compare with permissive float support only as a control: sin(pi) roundoff.
        mask=np.zeros_like(t,dtype=bool)
        for g in f:
            hits=np.any(g!=0,axis=0)
            mask|=hits[:,None]&hits[None,:]
        bill,configs=best_layout(words,bits,(r,b,c))
        row=dict(mode=mode,shape=[r,b,c],permissive_float_support_count=int(mask.sum()),exact_support=counts,
                 robust_gt1e_10_component_counts=np.unique(np.sum(np.abs(u)>1.e-10,axis=-1),return_counts=True)[0].tolist(),
                 best_static_dispatch=bill,tested_layout_counts=configs)
        print(mode,"exact support count",counts["group_coordinates_union"],"support floor",lower,"static bill",bill["J"],bill["angle_T_pass"],bill["total_Q"],bill["proxy_lambda52"],flush=True)
        dst=a.out/(mode+".npz")
        np.savez_compressed(dst,bits=bits,tree_edges=edges,actual=words,words=words[76:].reshape(r,b,-1),u=u)
        w=witness(t,f,4)
        row.update(group_aware_floor_Ha=w["combined_floor_Ha"],group_blind_floor_Ha=w["same_geometry_group_blind_floor_Ha"],
                   best_witness=w["best"])
        print(mode,"group-aware floor",row["group_aware_floor_Ha"],flush=True)
        if not a.skip_fit:
            coef,trace,x=chart_fit(t,f,c,a.sweeps)
            score=evaluate_words(load_inputs(dict(U=u,W=coef,H2_I=coef.sum(axis=1),H1_I=np.array(0.),
                                 Hsym_lower=np.zeros(t.shape[0]))),words,edges,bits)["error_2"]
            np.testing.assert_allclose(score,trace[-1],rtol=0.,atol=2e-8)
            row.update(matched_sweep_E2=trace,official_word_E2_Ha=score)
            np.savez_compressed(dst,bits=bits,tree_edges=edges,actual=words,words=words[76:].reshape(r,b,-1),u=u,w=coef)
            print(mode,"E2",score,trace,flush=True)
        row["archive_sha256"]=sha(dst)
        receipt["arms"].append(row)
        (a.out/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()

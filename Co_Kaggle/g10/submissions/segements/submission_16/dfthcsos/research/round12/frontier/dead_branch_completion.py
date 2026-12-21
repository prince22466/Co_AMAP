"""Complete inactive exact FeMoCo Givens words without moving physical orbitals."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs,evaluate_words
from minimum_mixed_basis import rank,estimate,emit

def dead_mask(words,edges,bits):
    """Propagate exact symbolic zero support on the ordered rooted tree."""
    live=np.zeros((len(words),len(edges)+1),dtype=bool)
    live[:,0]=True
    visited={0};dead=np.empty(words.shape,dtype=bool)
    quarter=1<<(bits-2)
    for i,(p,c) in enumerate(edges):
        assert p in visited and c not in visited
        a=live[:,p].copy()
        dead[:,i]=~a
        residue=words[:,i]%(2*quarter)
        live[:,p]=a&(residue!=quarter)
        live[:,c]=a&(residue!=0)
        visited.add(c)
    return dead

def masks_array(x):
    return np.packbits(x.T,axis=-1,bitorder="little").copy().view("<u8")

def from_masks(x):
    u=np.ascontiguousarray(x,dtype="<u8")
    return np.unpackbits(u.view(np.uint8),axis=1,bitorder="little").T

def residual_rank(z):
    # A pure-high component is constant over each low-address row.
    # Row-difference modulo constants has the same rank as the ANF mixed
    # matrix because at least one all-zero padded high window is present.
    return rank(min(int(n),int(n)^0xFFFFFFFFFFFFFFFF) for n in z)

def objective(x,cols,j):
    q=[residual_rank(x[k]^(x[k-j] if k>=j else 0)) for k in cols]
    return (sum((r+1)//2 for r in q),sum(q))

def subsets(z,free):
    p=np.asarray([0],dtype=np.uint64)
    g=p.copy()
    for r,f in zip(z,free,strict=True):
        p=np.concatenate((p,p^r))
        g=np.concatenate((g,g|f))
    return p,g

def optimize(words,dead,bits,j,sweeps,checks):
    assert bits==5
    assert np.all(((words>>4)^(words>>3))&1==0)
    n=len(words);hi=(n+63)//64
    assert hi<(1<<((n-1).bit_length()-6)) and hi<=12
    table=np.zeros((64*hi,words.shape[1]),bool)
    live=table.copy();table[:n]=((words>>4)&1)!=0;live[:n]=dead
    x=masks_array(table);allow=masks_array(live)
    allones=np.uint64(0xFFFFFFFFFFFFFFFF)
    init=objective(x,list(range(len(x))),j)
    trace=[dict(sweep=0,proposals_accepted=0,branch_paired_rank_bill=init[0],raw_branch_rank=init[1])]
    for sweep in range(sweeps):
        improvements=0
        for c in (range(x.shape[0]) if sweep%2 else reversed(range(x.shape[0]))):
            older=c-j
            old_l=x[older].copy() if older>=0 else np.zeros(hi,dtype=np.uint64)
            allow_l=allow[older] if older>=0 else np.zeros(hi,dtype=np.uint64)
            dx=x[c]^old_l
            if residual_rank(dx)<=1:continue
            pp,ff=subsets(dx,allow[c]|allow_l)
            proposals=[]
            for const in (np.uint64(0),allones):
                mismatch=pp^const
                valid=(mismatch!=0)&((mismatch&~ff)==0)
                for subset in np.flatnonzero(valid):
                    v=int(mismatch[subset])
                    proposals.append((v.bit_count(),int(subset),v))
            cols=[k for k in (older,c,c+j) if 0<=k<len(x)]
            start=objective(x,cols,j)
            best=start; winner=None
            old_r=x[c].copy()
            for _,subset,fix in sorted(proposals)[:checks]:
                rows=[h for h in range(hi) if (subset>>h)&1]
                orders=[(False,rows),(True,rows),(False,rows[::-1]),(True,rows[::-1])]
                for prefer_left,order in orders:
                    b_l=old_l.copy()
                    b_r=old_r.copy()
                    used=0
                    for left in (prefer_left,not prefer_left):
                        for h in order:
                            f=int((allow_l if left else allow[c])[h])&fix&~used
                            if not f:continue
                            (b_l if left else b_r)[h]^=np.uint64(f)
                            used|=f
                    assert used==fix
                    x[c]=b_r
                    if older>=0:x[older]=b_l
                    score=objective(x,cols,j)
                    if score<best:
                        best=score;winner=(b_l,b_r)
                x[c]=old_r
                if older>=0:x[older]=old_l
            if winner is not None:
                if older>=0:x[older]=winner[0]
                x[c]=winner[1];improvements+=1
        a=objective(x,list(range(len(x))),j)
        point=dict(sweep=sweep+1,proposals_accepted=improvements,branch_paired_rank_bill=a[0],
                   raw_branch_rank=a[1])
        trace.append(point); print(point,flush=True)
    b=from_masks(x)[:n]
    moved=b!=(((words>>4)&1)!=0)
    assert np.all(~moved|dead)
    return words^(moved.astype(np.int64)*24),trace

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--sweeps",type=int,default=3);p.add_argument("--checks",type=int,default=12)
    p.add_argument("--check",action="store_true")
    a=p.parse_args();a.out.mkdir()
    with np.load(a.archive,allow_pickle=False) as dat:d=dict(dat)
    t=d["actual"];e=d["tree_edges"];bits=int(d["bits"]);w=d["w"];u=d["u"];shape=w.shape
    dead=dead_mask(t,e,bits)
    old=reconstruct_u_vectors(t/(1<<(bits-1)),e)
    nt,trace=optimize(t,dead,bits,9,a.sweeps,a.checks)
    new=reconstruct_u_vectors(nt/(1<<(bits-1)),e)
    np.testing.assert_array_equal(nt&7,t&7)
    np.testing.assert_allclose(new,old,atol=2e-14)
    d.update(actual=nt,words=nt[len(e)+1:].reshape(d["words"].shape))
    np.savez_compressed(a.out/"diagnostic.npz",**d)
    model=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(u.shape[-1]*(u.shape[-1]+1)//2)))
    olderr=evaluate_words(model,t,e,bits)["error_2"]
    newerr=evaluate_words(model,nt,e,bits)["error_2"]
    np.testing.assert_allclose(olderr,newerr,atol=2e-13)
    rows={}
    for name,x in (("start",t),("completion",nt)):
        rows[name]=[estimate(x,bits,6,0,shape,9,mode) for mode in ("stock","quotient","weighted")]
        print(name,[(r["method"],r["angle_T_pass"],r["proxy_lambda52"]) for r in rows[name]],flush=True)
    champion=min(rows["completion"],key=lambda r:r["angle_T_pass"])
    emit(nt,bits,champion,a.out/"best",a.check)
    receipt=dict(scope="Exact fixed FeMoCo diagnostic words; no full score.",
        sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256((a.out/"diagnostic.npz").read_bytes()).hexdigest(),
        dynamically_dead_words=int(dead.sum()),actual_words=int(t.size),
        moved_words=int(np.count_nonzero(t!=nt)),
        max_vector_difference=float(np.max(np.abs(new-old))),trace=trace,
        official_e2=[olderr,newerr],exact_dirty_lookup="PASS" if a.check else "not_run",
        resource=rows)
    (a.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":main()

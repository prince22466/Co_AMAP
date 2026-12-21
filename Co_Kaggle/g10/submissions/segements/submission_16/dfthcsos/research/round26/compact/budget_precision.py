"""Exchange quantization precision for more FeMoCo group channels at fixed rows."""
import argparse, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from teacher_union import costs
from spectral_bank import fit_union, union_floor
from address_regroup import SEED_SHA, digest, N

def decode(words,edges,bits):
    return reconstruct_u_vectors(words/(1<<(bits-1)),edges)

def rounds(table,edges):
    half=table//2;odd=table%2
    reference=decode(table,edges,6)
    rng=np.random.default_rng(20261221)
    # Candidate b5 integer tables; no new precision or chemistry inputs.
    cases=[half,(half+odd)%32,np.rint(table/2.).astype(int)%32]
    cases.extend((half+odd*rng.integers(0,2,size=table.shape))%32 for i in range(10))
    choices=np.asarray(cases)
    u=np.stack([decode(q,edges,5) for q in choices])
    overlaps=np.abs(np.einsum("sij,ij->si",u,reference))
    nearest=np.argmax(overlaps,axis=0)
    per_row=choices[nearest,np.arange(len(table))]
    return dict(held_b6=table,floor_b5=cases[0],projector_b5=per_row),overlaps

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=5)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert digest(a.seed)==SEED_SHA
    src=dict(np.load(a.seed,allow_pickle=False));w=src["w"];R,B,C=w.shape
    t,pair,edges=read_target(a.s14)
    edges=src["tree_edges"]; table=src["actual"]
    ts,match=rounds(table,edges)
    result=[]
    for arm,actual in ts.items():
        bits=int(arm[-1]);u=decode(actual,edges,bits)[N:].reshape(R,B,N)
        f=pair.feature(u)
        floor=union_floor(t,f)
        for width in ((C,) if bits==6 else (C,18,21)):
            ext=np.zeros((R,B,width));ext[:,:,:C]=w
            wt,tr=fit_union(t,f,ext,a.steps)
            # Checked b5 decode and chemistry in exact (unsketched) packed
            # molecular coordinates. These low-precision rejected diagnostics
            # deliberately skip a redundant full 76^4 word replay.
            x=(wt.transpose(0,2,1)@f).reshape(R*width,-1)
            e2=float(np.linalg.norm(t-x.T@x))
            assert abs(e2-tr[-1])<3.e-8
            px=costs(actual,wt.shape,bits)[0]
            filename=f"{arm}-C{width}"
            out=a.out/f"{filename}.npz"
            np.savez_compressed(out,u=u,w=wt,tree_edges=edges,bits=bits,actual=actual,
                                words=actual[N:].reshape(R,B,-1))
            it=dict(arm=arm,shape=list(wt.shape),bits=bits,E2_exact_Ha=e2,trace=tr,
                fixed_span_floor_Ha=floor,resource_card=px,archive_sha256=digest(out),name=filename)
            result.append(it)
            print(filename,it,flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SEED_SHA,
        target_sha256=digest(a.s14),scope="Paired original FeMoCo decoded packed chemistry plus static lookup bill",
        mean_floor_overlap=float(match[0].mean()),mean_selected_overlap=float(match.max(axis=0).mean()),
        b6_odd_word_positions=int(np.sum(table[N:]%2)),results=result),indent=2)+"\n")

if __name__=="__main__":
    main()

"""Fixed FeMoCo lookup ablation: change only the order of disjoint Givens."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from compact_lookup_frontier import case, mixed_count, dfs_dims, score_card
from banked_anf import anf_coefficients, output_basis
from compact_qrom import bit_table

def order(edges,words,j,rng,greedy):
    # Preserve the order of every noncommuting pair. Adjacent swaps of
    # rotations on disjoint orbitals leave the physical operator unchanged.
    groups=[set(row.tolist()) for row in edges]
    left=list(range(len(edges))); chosen=[]
    info=np.array([np.count_nonzero(words[:,k,None]^words,axis=0) for k in left])
    while left:
        eligible=[k for i,k in enumerate(left) if not any(groups[k]&groups[l] for l in left[:i])]
        if greedy and len(chosen)>=j:
            prev=chosen[-j]
            jump=np.array([info[prev,t] for t in eligible])
            pick=rng.choice(np.array(eligible)[jump==jump.min()])
        else:
            pick=rng.choice(eligible)
        left.remove(pick)
        chosen.append(int(pick))
    return np.asarray(chosen)

def run(path,repeats):
    shape,bits,_,words,_,metrics=case(path)
    with np.load(path,allow_pickle=False) as d: edges=d["tree_edges"]
    physical=reconstruct_u_vectors(words/(1<<(bits-1)),edges)
    rng=np.random.default_rng(1285)
    results=[]
    for j in (5,7):
        n=(len(words)-1).bit_length()
        width,fixed=dfs_dims(n,j*bits,6,0)
        if width>128: continue
        def screen(idx):
            np.testing.assert_array_equal(physical,reconstruct_u_vectors(words[:,idx]/(1<<(bits-1)),edges[idx]))
            terms=0
            for batch in batch_deltas(words[:,idx],j):
                f=anf_coefficients(output_basis(bit_table(batch,bits))[0])
                terms+=fixed+mixed_count(f,6,0)
            return score_card(shape,bits,j,terms,width,"exact DFS estimator",low_split=6,prefix_bits=0)
        arms=[]
        for name in ("canonical","random","word_similarity"):
            rows=[]
            for _ in range(1 if name=="canonical" else repeats):
                idx=np.arange(len(edges)) if name=="canonical" else order(edges,words,j,rng,name=="word_similarity")
                rows.append(dict(**screen(idx),order=idx.tolist()))
            arms.append({"arm":name,"trial_count":len(rows),"best":min(rows,key=lambda a:a["angle_T_pass"]),
                         "counts":[r["angle_T_pass"] for r in rows]})
        results.append({"J":j,"arms":arms})
    return {"scope":"Same fixed molecular words and vectors; resource estimator only.","shape":shape,"bits":bits,
            "input":path.name,"source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"error_2_ha":metrics["error_2"],"results":results}

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--repeats",type=int,default=10)
    a.add_argument("sources",nargs="+",type=Path)
    p=a.parse_args()
    p.out.write_text(json.dumps([run(s,p.repeats) for s in p.sources],indent=2)+"\n")
